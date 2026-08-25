# firmware/glove — Smart Gym Glove firmware (WS-2)

Firmware for the smart glove that streams sensor data to the UNO Q over BLE.

## Hackathon-phase scope (budget build)

Dev-board form factor (breadboard is fine). One glove first, then mirror for the second.
Parts: **ESP32-C3-MINI-1** (MCU/BLE) + **MPU6050** (IMU, I2C) + **FSR406** (single palm-center
pressure taxel, native ADC1). See `hardware/glove_schematic.svg` for wiring.

- Sample **MPU6050 6-axis IMU** (accel + gyro) over I2C at a fixed rate (target 100 Hz).
  Magnetometer not used (MPU6050 has none) — gyms are magnetically noisy (plates/bar) anyway,
  and coaching needs relative motion, not absolute heading.
- Read the **single FSR406 palm-center taxel** via native ADC1 (GPIO3, voltage divider with a
  10 kΩ pulldown — see schematic). Budget cut from the original 5–6 taxel array: gives total
  grip force / fatigue trend only, not per-finger symmetry or distribution.
- Pack samples into a binary BLE packet with a **monotonic timestamp** (needed for fusion
  time-sync — see ADR-0002).
- Expose a **custom GATT service**: sensor-stream characteristic (notify).
- Advertise as `GymMind-Glove-<GLOVE_ID>` (e.g. `GymMind-Glove-0` / `GymMind-Glove-1`) so
  `runtime/sensor_manager` can tell the two physical gloves apart by BLE scan alone, before
  connecting. Flip `GLOVE_ID` in `src/main.cpp` when flashing the mirror glove, then rebuild
  `build_output/` for that glove separately (each `GLOVE_ID` needs its own binary — the same
  `.bin` cannot serve both gloves).

## Deferred

OTA update, second-glove pairing polish, power optimization, custom PCB, multi-taxel pressure
array (post-budget-cut) — Phase 2+.

## Stack

- **ESP32-C3-MINI-1** dev board (RISC-V, BLE 5.0, 5x native ADC1 channels).
- Arduino-ESP32 core or ESP-IDF; `Wire` (I2C) + `analogRead` (ADC) — no RTOS features needed
  for this simple a sampling loop.

## BLE packet sketch (draft — align with `runtime/sensor_manager`)

```
uint32 timestamp_us     # glove monotonic clock
int16  accel[3]         # MPU6050, raw LSB (±2g range)
int16  gyro[3]          # MPU6050, raw LSB (±250 dps range)
uint16 pressure         # single FSR406 taxel, raw ADC counts (0-4095, 12-bit)
uint8  glove_id         # 0 = left, 1 = right
uint8  seq              # rolling sequence for drop detection
```

## Left/right glove identity

The advertised name is a pre-connection *hint* only. `runtime/sensor_manager`'s
`GloveRegistry` pins each physical glove (by its stable BLE MAC address) to a role on first
sight, persists that mapping, and cross-checks it against the in-packet `glove_id` byte once
connected — so a mislabeled name or a later re-flash gets caught loudly instead of silently
swapping which hand gets coached. See `runtime/sensor_manager/registry.py`.

## Next steps

1. Wire per `hardware/glove_schematic.svg`; verify I2C addr 0x68 (MPU6050 AD0 low) and ADC
   reading on GPIO3.
2. Bring up IMU sampling + serial dump; verify rate/jitter.
3. Add BLE GATT streaming; verify throughput to the UNO Q.
4. `runtime/sensor_manager` (built) — BLE central, packet decode, left/right registry. Next:
   wire its `SensorManager.samples` queue into `runtime/fusion` once that module exists.
