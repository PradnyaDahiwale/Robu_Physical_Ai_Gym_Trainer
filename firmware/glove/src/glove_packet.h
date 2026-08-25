// Wire format sent over BLE notify. Must match firmware/glove/README.md's packet
// sketch and whatever runtime/sensor_manager parses on the UNO Q side.
#pragma once

#include <stdint.h>

#pragma pack(push, 1)
struct GlovePacket {
  uint32_t timestamp_us;  // glove monotonic clock (micros() since boot)
  int16_t  accel[3];      // MPU6050 raw LSB, ±2g range
  int16_t  gyro[3];       // MPU6050 raw LSB, ±250 dps range
  uint16_t pressure;      // single FSR406 taxel, raw ADC counts (12-bit, 0-4095)
  uint8_t  glove_id;      // 0 = left, 1 = right
  uint8_t  seq;           // rolling sequence number, wraps at 256
};
#pragma pack(pop)

static_assert(sizeof(GlovePacket) == 20, "GlovePacket layout drifted from the documented wire format");
