"""BLE central: scans for both gloves, connects, subscribes, decodes packets.

Runs bleak's asyncio client on a background thread and exposes a plain
`queue.Queue[GloveSample]` -- the same pattern `runtime/voice.py` uses for its TTS
worker, so callers (fusion, decision_engine) never touch asyncio.

Left/right identity (ties into GloveRegistry):
  1. Pre-connection hint from the BLE advertised name ("GymMind-Glove-<id>").
  2. `GloveRegistry.resolve()` turns that hint into an authoritative MAC->role
     mapping, persisted across runs.
  3. Once the first packet arrives, `GloveRegistry.confirm()` cross-checks the
     in-packet glove_id byte against the registered role and raises on mismatch
     (e.g. firmware GLOVE_ID and the registry disagree for this physical device).

Clock sync (ADR-0002): the current firmware's characteristic is notify-only (no
write-back channel), so a true two-way handshake isn't possible yet. Instead each
glove gets a one-way min-filter offset estimate: BLE notify one-way latency has a
real physical lower bound, so the minimum observed (host_recv_time - glove_ts) over
a rolling window converges on the true offset from below. Good enough to align
onto the host's reference clock for fusion; revisit if `tools/time_sync` shows the
residual is too noisy.
"""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass

from .glove_packet import GATT_SENSOR_CHAR_UUID, GATT_SERVICE_UUID, GlovePacket, role_from_advertised_name
from .registry import GloveRegistry

SCAN_TIMEOUT_S = 10.0
RECONNECT_DELAY_S = 2.0
OFFSET_WINDOW = 50  # rolling min-filter window for clock-offset estimation


@dataclass(frozen=True)
class GloveSample:
    role: str               # "left" | "right" -- authoritative, from GloveRegistry
    address: str            # BLE MAC address
    packet: GlovePacket
    host_recv_time: float   # time.monotonic() when the notification arrived
    host_timestamp_us: int  # packet.timestamp_us mapped onto the host clock


class _ClockSync:
    """Per-glove one-way min-filter offset estimator. See module docstring."""

    def __init__(self) -> None:
        self._recent: deque[float] = deque(maxlen=OFFSET_WINDOW)

    def update(self, glove_timestamp_us: int, host_recv_time: float) -> int:
        offset_s = host_recv_time - (glove_timestamp_us / 1e6)
        self._recent.append(offset_s)
        best_offset_s = min(self._recent)
        return int((glove_timestamp_us / 1e6 + best_offset_s) * 1e6)


class SensorManager:
    """Scans for GymMind gloves, connects both, and yields decoded samples."""

    def __init__(self, registry: GloveRegistry | None = None,
                 expected_roles: tuple[str, ...] = ("left", "right")):
        self.registry = registry or GloveRegistry()
        self._expected_roles = set(expected_roles)
        self.samples: "queue.Queue[GloveSample]" = queue.Queue()
        self._connected_roles: set[str] = set()
        self._clock_sync: dict[str, _ClockSync] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- lifecycle ------------------------------------------------------------
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    @property
    def connected_roles(self) -> set[str]:
        return set(self._connected_roles)

    # -- background asyncio loop ----------------------------------------------
    def _run_loop(self) -> None:
        asyncio.run(self._main())

    async def _main(self) -> None:
        tasks: dict[str, asyncio.Task] = {}
        while not self._stop.is_set():
            missing = self._expected_roles - self._connected_roles - set(tasks)
            if missing:
                found = await self._scan_for(missing)
                for role, (address, name) in found.items():
                    tasks[role] = asyncio.create_task(self._connect_and_stream(role, address, name))
            done = [role for role, t in tasks.items() if t.done()]
            for role in done:
                self._connected_roles.discard(role)
                del tasks[role]
            await asyncio.sleep(RECONNECT_DELAY_S)
        for t in tasks.values():
            t.cancel()

    async def _scan_for(self, wanted_roles: set[str]) -> dict[str, tuple[str, str]]:
        from bleak import BleakScanner

        found: dict[str, tuple[str, str]] = {}
        devices = await BleakScanner.discover(timeout=SCAN_TIMEOUT_S, service_uuids=[GATT_SERVICE_UUID])
        for d in devices:
            hint = role_from_advertised_name(d.name)
            try:
                role = self.registry.resolve(d.address, hint)
            except Exception:
                continue  # unregistered device with no usable hint -- skip until registered
            if role in wanted_roles and role not in found:
                found[role] = (d.address, d.name or "")
        return found

    async def _connect_and_stream(self, role: str, address: str, name: str) -> None:
        from bleak import BleakClient

        try:
            async with BleakClient(address) as client:
                self._connected_roles.add(role)
                self._clock_sync.setdefault(address, _ClockSync())

                def on_notify(_char, data: bytearray) -> None:
                    self._handle_notification(role, address, bytes(data))

                await client.start_notify(GATT_SENSOR_CHAR_UUID, on_notify)
                while client.is_connected and not self._stop.is_set():
                    await asyncio.sleep(0.5)
        finally:
            self._connected_roles.discard(role)

    def _handle_notification(self, role: str, address: str, data: bytes) -> None:
        packet = GlovePacket.decode(data)
        self.registry.confirm(address, packet.role)  # raises on hint/glove_id mismatch
        host_recv_time = time.monotonic()
        clock_sync = self._clock_sync.setdefault(address, _ClockSync())
        host_timestamp_us = clock_sync.update(packet.timestamp_us, host_recv_time)
        self.samples.put(GloveSample(role, address, packet, host_recv_time, host_timestamp_us))
