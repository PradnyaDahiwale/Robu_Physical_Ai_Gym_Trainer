# hardware/ — Glove sensor layout

Engineering diagrams for the smart-glove hardware (WS-2). Budget build: single palm-center
FSR + 6-axis IMU on an ESP32-C3-MINI-1 — no per-finger array, no haptic motor.

## `glove_sensor_layout.svg`

Palmar (inside) view of the **left** glove showing where each sensor sits and why.
Open in any browser. Mirror the layout for the right glove (`glove_id`: 0=left, 1=right).

| Sensor | Part | Location | Why there |
|---|---|---|---|
| **6-axis IMU** | MPU6050 (GY-521 breakout) | Back of hand, over the metacarpals | Rigid mount → least soft-tissue wobble. Carries motion/rep/tempo — the primary glove signal. 100 Hz, I2C. No magnetometer — gyms are magnetically noisy (plates/bar), and coaching needs relative motion, not absolute heading. |
| **Palm-center FSR** | Interlink FSR406, 39.6mm sq., single zone | Thenar/palm-center, under the bar/DB contact line | Budget cut from the original 5–6 taxel array: only total grip force / fatigue trend, not per-finger symmetry or distribution. ~0.2–20 N repeatable range (same ceiling as any resistive FSR) — relative signal, not absolute kg. |
| **MCU + BLE + battery** | ESP32-C3-MINI-1 + LiPo | Wrist cuff | Heaviest parts at the wrist = least interference with hand motion. Samples the IMU (I2C) and FSR (native ADC1, no expander needed for a single channel), packs the timestamped BLE packet. |

## `glove_schematic.svg`

Electrical wiring: MPU6050 on the I2C bus (GPIO4/5), FSR406 as a voltage divider (3V3 → FSR →
node → 10 kΩ → GND) into native ADC1 (GPIO3), LiPo + TP4056 USB-C charge module. No I2C ADC
expander (ADS1115) needed — dropped once the sensor count fell to one analog channel, which
ESP32-C3's 5 native ADC1 pins (GPIO0–4) cover directly. ADC2 (GPIO5) is intentionally unused
for analog — Espressif errata flags it unreliable while BLE is active.

Wiring: the FSR flex lead runs from the palm to the wrist MCU **along the back of the hand**
(least flexion → protects the wiring). BLE packet format: see `firmware/glove/README.md`.

Sensor-range rationale (why the FSR's ~10–20 N ceiling is fine for the demo, options if you
need more): captured in the pressure-sensor discussion — the glove is the **risky parallel
track**, so keep it simple; vision + voice is the guaranteed demo.
