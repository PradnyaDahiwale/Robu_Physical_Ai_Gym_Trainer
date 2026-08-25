#!/bin/bash
# Flash the GymMind AI glove firmware onto an ESP32-C3-MINI-1 board.
#
# Usage: ./flash.sh /dev/ttyUSB0        (or /dev/ttyACM0, COM5, etc.)
#
# Requires esptool.py (installed automatically as a PlatformIO dependency;
# if you don't have PlatformIO, `pip install esptool` works standalone too).

set -euo pipefail

PORT="${1:-}"
if [ -z "$PORT" ]; then
  echo "Usage: $0 <serial-port>  (e.g. /dev/ttyUSB0)"
  exit 1
fi

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

esptool.py \
  --chip esp32c3 \
  --port "$PORT" \
  --baud 460800 \
  write_flash \
  --flash_mode qio \
  --flash_freq 80m \
  --flash_size 4MB \
  0x0     "$DIR/bootloader.bin" \
  0x8000  "$DIR/partitions.bin" \
  0x10000 "$DIR/firmware.bin"

echo "Done. Open a serial monitor at 115200 baud to see '[glove] ready, advertising as GymMind-Glove-0'."
