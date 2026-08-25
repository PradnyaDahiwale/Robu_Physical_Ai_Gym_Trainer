"""Tests for runtime.sensor_manager: GlovePacket codec + GloveRegistry.

Pure logic, no real BLE (bleak) or hardware needed. Runs with pytest OR
standalone (`python3 tests/test_sensor_manager.py`).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from runtime.sensor_manager.glove_packet import GlovePacket, role_from_advertised_name
from runtime.sensor_manager.registry import GloveRegistry, GloveRoleConflict


# ------------------------------------------------------------ packet codec --
def _make_bytes(glove_id: int, seq: int) -> bytes:
    import struct
    return struct.pack("<I3h3hHBB", 12345, 1, -2, 3, -4, 5, -6, 2048, glove_id, seq)


def test_decode_roundtrip_fields():
    pkt = GlovePacket.decode(_make_bytes(glove_id=0, seq=7))
    assert pkt.timestamp_us == 12345
    assert pkt.accel == (1, -2, 3)
    assert pkt.gyro == (-4, 5, -6)
    assert pkt.pressure == 2048
    assert pkt.glove_id == 0
    assert pkt.seq == 7


def test_decode_wrong_length_raises():
    try:
        GlovePacket.decode(b"\x00" * 19)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_glove_id_maps_to_role():
    assert GlovePacket.decode(_make_bytes(0, 0)).role == "left"
    assert GlovePacket.decode(_make_bytes(1, 0)).role == "right"


def test_advertised_name_role_hint():
    assert role_from_advertised_name("GymMind-Glove-0") == "left"
    assert role_from_advertised_name("GymMind-Glove-1") == "right"
    assert role_from_advertised_name("GymMind-Glove-9") is None  # no glove_id 9
    assert role_from_advertised_name("SomeOtherDevice") is None
    assert role_from_advertised_name(None) is None


# ------------------------------------------------------------- registry ----
def _tmp_registry() -> GloveRegistry:
    tmp = Path(tempfile.mkdtemp()) / "glove_registry.json"
    return GloveRegistry(path=tmp)


def test_register_and_role_of():
    reg = _tmp_registry()
    reg.register("AA:BB:CC:DD:EE:01", "left")
    assert reg.role_of("aa:bb:cc:dd:ee:01") == "left"  # case-insensitive
    assert reg.role_of("AA:BB:CC:DD:EE:02") is None


def test_register_rejects_duplicate_role_on_different_address():
    reg = _tmp_registry()
    reg.register("AA:BB:CC:DD:EE:01", "left")
    try:
        reg.register("AA:BB:CC:DD:EE:02", "left")
        assert False, "expected GloveRoleConflict"
    except GloveRoleConflict:
        pass


def test_register_same_address_same_role_is_idempotent():
    reg = _tmp_registry()
    reg.register("AA:BB:CC:DD:EE:01", "left")
    reg.register("AA:BB:CC:DD:EE:01", "left")  # no raise
    assert reg.role_of("AA:BB:CC:DD:EE:01") == "left"


def test_resolve_auto_registers_from_hint_then_persists():
    tmp = Path(tempfile.mkdtemp()) / "glove_registry.json"
    reg1 = GloveRegistry(path=tmp)
    role = reg1.resolve("AA:BB:CC:DD:EE:01", hint_role="left")
    assert role == "left"

    reg2 = GloveRegistry(path=tmp)  # reload from disk
    assert reg2.role_of("AA:BB:CC:DD:EE:01") == "left"


def test_resolve_without_hint_raises_for_unknown_address():
    reg = _tmp_registry()
    try:
        reg.resolve("AA:BB:CC:DD:EE:01", hint_role=None)
        assert False, "expected GloveRoleConflict"
    except GloveRoleConflict:
        pass


def test_confirm_matching_role_is_silent():
    reg = _tmp_registry()
    reg.register("AA:BB:CC:DD:EE:01", "left")
    reg.confirm("AA:BB:CC:DD:EE:01", observed_role="left")  # no raise


def test_confirm_mismatched_role_raises():
    reg = _tmp_registry()
    reg.register("AA:BB:CC:DD:EE:01", "left")
    try:
        reg.confirm("AA:BB:CC:DD:EE:01", observed_role="right")
        assert False, "expected GloveRoleConflict"
    except GloveRoleConflict:
        pass


# ------------------------------------------------------------- standalone --
if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {fn.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            print(f"  ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(fns)} passed")
    sys.exit(0 if passed == len(fns) else 1)
