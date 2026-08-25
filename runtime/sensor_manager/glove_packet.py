"""GlovePacket wire-format codec.

Mirrors firmware/glove/src/glove_packet.h byte-for-byte -- 20 bytes, little-endian
(native ESP32 byte order):

    uint32 timestamp_us; int16 accel[3]; int16 gyro[3]; uint16 pressure;
    uint8 glove_id; uint8 seq;
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass

# service/characteristic UUIDs -- must match firmware/glove/src/main.cpp
GATT_SERVICE_UUID = "9c6f0001-2a5b-4e3a-8f1d-6c1b7a9d2e01"
GATT_SENSOR_CHAR_UUID = "9c6f0002-2a5b-4e3a-8f1d-6c1b7a9d2e01"

# advertised name pattern set by firmware bleInit()/advertisedName(): "GymMind-Glove-<id>"
_ADV_NAME_RE = re.compile(r"^GymMind-Glove-(\d+)$")

_STRUCT = struct.Struct("<I3h3hHBB")  # timestamp_us, accel[3], gyro[3], pressure, glove_id, seq

ROLE_BY_GLOVE_ID = {0: "left", 1: "right"}
GLOVE_ID_BY_ROLE = {v: k for k, v in ROLE_BY_GLOVE_ID.items()}


@dataclass(frozen=True)
class GlovePacket:
    timestamp_us: int
    accel: tuple[int, int, int]
    gyro: tuple[int, int, int]
    pressure: int
    glove_id: int
    seq: int

    @property
    def role(self) -> str | None:
        """Left/right per the in-band glove_id byte -- only known once a packet arrives."""
        return ROLE_BY_GLOVE_ID.get(self.glove_id)

    @classmethod
    def decode(cls, data: bytes) -> "GlovePacket":
        if len(data) != _STRUCT.size:
            raise ValueError(f"expected {_STRUCT.size}-byte GlovePacket, got {len(data)}")
        ts, ax, ay, az, gx, gy, gz, pressure, glove_id, seq = _STRUCT.unpack(data)
        return cls(ts, (ax, ay, az), (gx, gy, gz), pressure, glove_id, seq)

    def encode(self) -> bytes:
        """Serialize to the same 20 bytes the firmware sends.

        The inverse of `decode`, added for the virtual IMU
        (runtime/sensor_manager/virtual_imu.py): routing synthesized samples
        through the real wire format means the codec, the LSB scaling and the
        int16 saturation limits are all exercised for real rather than bypassed,
        so a virtual session cannot succeed in a way a hardware session would not.

        Fields are CLAMPED to their wire ranges rather than allowed to raise,
        because that is what the hardware does: an MPU6050 pegged past its
        configured full scale returns the rail, it does not error. Silently
        wrapping (which struct would do) would instead turn a hard acceleration
        into a large negative one.
        """
        def _i16(v: float) -> int:
            return max(-32768, min(32767, int(round(v))))

        return _STRUCT.pack(
            self.timestamp_us & 0xFFFFFFFF,
            *(_i16(v) for v in self.accel),
            *(_i16(v) for v in self.gyro),
            max(0, min(0xFFFF, int(self.pressure))),
            self.glove_id & 0xFF,
            self.seq & 0xFF,
        )


def role_from_advertised_name(name: str | None) -> str | None:
    """Pre-connection left/right hint from the BLE advertised name (see main.cpp::advertisedName).

    Only a hint -- the in-packet glove_id byte (GlovePacket.role) is authoritative once
    connected. Returns None if the name doesn't match the expected pattern.
    """
    if not name:
        return None
    m = _ADV_NAME_RE.match(name)
    if not m:
        return None
    return ROLE_BY_GLOVE_ID.get(int(m.group(1)))
