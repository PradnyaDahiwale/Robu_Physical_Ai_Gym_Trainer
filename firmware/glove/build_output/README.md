# build_output/ — loadable glove firmware images

Prebuilt from `firmware/glove/src/main.cpp` via PlatformIO (`esp32-c3-devkitm-1` board,
Arduino framework). Verified build: RAM 11.8% (38820/327680 B), Flash 77.6%
(1017658/1310720 B) — plenty of headroom.

**This build is `GLOVE_ID=0` (left)**, matching the checked-in `main.cpp`. To build the
mirror (right) glove: edit `GLOVE_ID` to `1` in `src/main.cpp`, `pio run`, and copy the
three `.bin` files into a separate directory (e.g. `build_output_right/`) — don't overwrite
this one, since flashing the same image onto both gloves would make them indistinguishable
again (see "Left/right glove identity" in `../README.md`).

## Files

| File | Flash offset | Purpose |
|---|---|---|
| `bootloader.bin` | `0x0` | 2nd-stage bootloader |
| `partitions.bin` | `0x8000` | Partition table |
| `firmware.bin` | `0x10000` | Application (glove sensor sampling + BLE) |

## Flashing

Once the ESP32-C3-MINI-1 board is on hand:

```bash
pip install esptool   # if not already available
./flash.sh /dev/ttyUSB0   # replace with your board's serial port
```

Or manually:

```bash
esptool.py --chip esp32c3 --port /dev/ttyUSB0 --baud 460800 write_flash \
  --flash_mode qio --flash_freq 80m --flash_size 4MB \
  0x0     bootloader.bin \
  0x8000  partitions.bin \
  0x10000 firmware.bin
```

After flashing, open a serial monitor at 115200 baud — it should print
`[glove] ready, advertising as GymMind-Glove-0`. Scan for BLE device
`GymMind-Glove-0` to confirm it's advertising the sensor-stream service
(UUID `9c6f0001-...`). `runtime/sensor_manager` uses this advertised name as a
pre-connection left/right hint (`GymMind-Glove-0` = left, `-1` = right).

## Rebuilding from source

```bash
cd firmware/glove
pio run                       # rebuild
pio run -t upload --upload-port /dev/ttyUSB0   # build + flash in one step
```

See `../README.md` for wiring (I2C for the MPU6050, ADC1/GPIO3 for the FSR406) and
`../../hardware/glove_schematic.svg` for the full schematic.
