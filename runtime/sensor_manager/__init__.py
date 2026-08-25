"""GymMind AI — glove BLE ingest (WS-4 / WS-9).

Public surface: `SensorManager` (scan/connect/subscribe/decode both gloves),
`FakeSensorManager` (synthetic samples for demo/dev), `VirtualImuManager`
(MPU6050 samples derived from vision geometry -- no hardware, but tracks the real
arm), `GlovePacket` (wire-format codec), and `GloveRegistry` (left/right identity).
"""

from __future__ import annotations

from .glove_packet import GATT_SENSOR_CHAR_UUID, GATT_SERVICE_UUID, GlovePacket, role_from_advertised_name
from .registry import GloveRegistry
from .ble_central import GloveSample, SensorManager
from .fake_sensor import FakeSensorManager
from .virtual_imu import VirtualImuManager

__all__ = [
    "GlovePacket",
    "GATT_SERVICE_UUID",
    "GATT_SENSOR_CHAR_UUID",
    "role_from_advertised_name",
    "GloveRegistry",
    "GloveSample",
    "SensorManager",
    "FakeSensorManager",
    "VirtualImuManager",
]
