// GymMind AI — smart glove firmware (budget build)
// ESP32-C3-MINI-1 + MPU6050 (I2C) + single FSR406 (native ADC1).
// Samples both sensors at ~100 Hz, packs a GlovePacket, notifies over a custom BLE GATT
// service. See hardware/glove_schematic.svg for wiring and firmware/glove/README.md for
// the packet layout this must match.

#include <Arduino.h>
#include <Wire.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>

#include "glove_packet.h"

// ---- Board wiring (hardware/glove_schematic.svg) ----
static constexpr uint8_t PIN_SDA = 4;
static constexpr uint8_t PIN_SCL = 5;
static constexpr uint8_t PIN_FSR = 3;   // ADC1_CH3, native ADC — no expander needed
static constexpr uint8_t GLOVE_ID = 0;  // 0 = left, 1 = right; flip when flashing the mirror

// ---- MPU6050 (I2C addr 0x68 with AD0 tied low) ----
static constexpr uint8_t MPU_ADDR = 0x68;
static constexpr uint8_t MPU_REG_PWR_MGMT_1 = 0x6B;
static constexpr uint8_t MPU_REG_ACCEL_XOUT_H = 0x3B;

// ---- Sampling ----
static constexpr uint32_t SAMPLE_PERIOD_US = 10000;  // 100 Hz

// ---- Custom GATT service (matches firmware/glove/README.md) ----
static constexpr char SERVICE_UUID[] = "9c6f0001-2a5b-4e3a-8f1d-6c1b7a9d2e01";
static constexpr char SENSOR_CHAR_UUID[] = "9c6f0002-2a5b-4e3a-8f1d-6c1b7a9d2e01";

static BLECharacteristic *g_sensorChar = nullptr;
static bool g_bleConnected = false;
static uint8_t g_seq = 0;

class ConnCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer *) override { g_bleConnected = true; }
  void onDisconnect(BLEServer *server) override {
    g_bleConnected = false;
    server->getAdvertising()->start();  // keep advertising so the UNO Q can reconnect
  }
};

static void mpuInit() {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(MPU_REG_PWR_MGMT_1);
  Wire.write(0x00);  // wake from sleep, default clock
  Wire.endTransmission();
}

// Reads accel[3] + gyro[3] as raw LSBs (default ±2g / ±250dps ranges).
static void mpuReadAccelGyro(int16_t accel[3], int16_t gyro[3]) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(MPU_REG_ACCEL_XOUT_H);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, (uint8_t)14, (uint8_t)true);

  int16_t raw[7];  // accel x/y/z, temp, gyro x/y/z
  for (int i = 0; i < 7; ++i) {
    uint8_t hi = Wire.read();
    uint8_t lo = Wire.read();
    raw[i] = (int16_t)((hi << 8) | lo);
  }
  accel[0] = raw[0];
  accel[1] = raw[1];
  accel[2] = raw[2];
  gyro[0] = raw[4];
  gyro[1] = raw[5];
  gyro[2] = raw[6];
}

// Advertised name encodes GLOVE_ID (e.g. "GymMind-Glove-0" / "GymMind-Glove-1") so the
// two physical gloves are distinguishable by BLE scan alone, before connecting -- the
// UNO Q's sensor_manager uses this as the pre-connection left/right hint (see
// runtime/sensor_manager/glove_packet.py::glove_id_from_advertised_name).
static String advertisedName() {
  return String("GymMind-Glove-") + GLOVE_ID;
}

static void bleInit() {
  BLEDevice::init(advertisedName().c_str());
  BLEServer *server = BLEDevice::createServer();
  server->setCallbacks(new ConnCallbacks());

  BLEService *service = server->createService(SERVICE_UUID);
  g_sensorChar = service->createCharacteristic(
      SENSOR_CHAR_UUID, BLECharacteristic::PROPERTY_NOTIFY);
  g_sensorChar->addDescriptor(new BLE2902());
  service->start();

  BLEAdvertising *advertising = BLEDevice::getAdvertising();
  advertising->addServiceUUID(SERVICE_UUID);
  advertising->setScanResponse(true);
  advertising->start();
}

void setup() {
  Serial.begin(115200);

  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(400000);
  mpuInit();

  analogReadResolution(12);  // 0-4095, matches GlovePacket.pressure width

  bleInit();

  Serial.print("[glove] ready, advertising as ");
  Serial.println(advertisedName());
}

void loop() {
  static uint32_t nextSampleUs = 0;
  uint32_t nowUs = micros();
  if ((int32_t)(nowUs - nextSampleUs) < 0) {
    return;  // busy-wait-free pacing to ~100 Hz
  }
  nextSampleUs = nowUs + SAMPLE_PERIOD_US;

  GlovePacket pkt;
  pkt.timestamp_us = nowUs;
  mpuReadAccelGyro(pkt.accel, pkt.gyro);
  pkt.pressure = (uint16_t)analogRead(PIN_FSR);
  pkt.glove_id = GLOVE_ID;
  pkt.seq = g_seq++;

  if (g_bleConnected && g_sensorChar != nullptr) {
    g_sensorChar->setValue(reinterpret_cast<uint8_t *>(&pkt), sizeof(pkt));
    g_sensorChar->notify();
  }
}
