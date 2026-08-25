"""Persisted left/right identity for each physical glove.

Why this exists: the firmware's BLE advertised name ("GymMind-Glove-<id>") gives a
pre-connection left/right *hint*, but nothing stops someone from swapping which
physical glove got flashed with GLOVE_ID=0 vs 1, or re-flashing one later. The
registry pins each physical glove (by its stable BLE MAC address) to a role, so a
mislabeled advertised name doesn't silently reassign hands mid-session.

First-seen flow: an unknown MAC address is auto-registered using the advertised-name
hint (or, failing that, the first in-band glove_id byte seen). Once registered, the
MAC->role mapping is authoritative and persisted to disk; a later mismatch (e.g. the
advertised name says left but the packet's glove_id says right) raises so the operator
notices instead of silently coaching the wrong hand.
"""

from __future__ import annotations

import json
from pathlib import Path

from .glove_packet import ROLE_BY_GLOVE_ID

DEFAULT_REGISTRY_PATH = Path(__file__).with_name("glove_registry.json")

VALID_ROLES = frozenset(ROLE_BY_GLOVE_ID.values())  # {"left", "right"}


class GloveRoleConflict(RuntimeError):
    """A glove's observed identity disagrees with its registered role."""


class GloveRegistry:
    def __init__(self, path: Path | str | None = None):
        self._path = Path(path) if path is not None else DEFAULT_REGISTRY_PATH
        self._by_address: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        if self._path.exists():
            self._by_address = json.loads(self._path.read_text())

    def _save(self) -> None:
        self._path.write_text(json.dumps(self._by_address, indent=2, sort_keys=True))

    def role_of(self, address: str) -> str | None:
        return self._by_address.get(address.upper())

    def register(self, address: str, role: str) -> None:
        if role not in VALID_ROLES:
            raise ValueError(f"role must be one of {sorted(VALID_ROLES)}, got {role!r}")
        address = address.upper()
        existing = self._by_address.get(address)
        other = next((a for a, r in self._by_address.items() if r == role and a != address), None)
        if other is not None:
            raise GloveRoleConflict(
                f"{address} can't register as {role!r}: {other} already holds that role "
                f"(unregister it first, or use resolve() to auto-assign)"
            )
        if existing is not None and existing != role:
            raise GloveRoleConflict(
                f"{address} is already registered as {existing!r}, refusing to overwrite with {role!r}"
            )
        self._by_address[address] = role
        self._save()

    def resolve(self, address: str, hint_role: str | None) -> str:
        """Return the address's registered role, auto-registering from `hint_role` on first sight.

        `hint_role` is typically the pre-connection advertised-name hint. Raises
        GloveRoleConflict if the address is already registered under a different role.
        """
        address = address.upper()
        known = self._by_address.get(address)
        if known is not None:
            return known
        if hint_role not in VALID_ROLES:
            raise GloveRoleConflict(
                f"{address} is not registered and no valid role hint was given "
                f"(got {hint_role!r}) -- register it explicitly"
            )
        self.register(address, hint_role)
        return hint_role

    def confirm(self, address: str, observed_role: str | None) -> None:
        """Cross-check the in-packet glove_id byte against the registered role.

        Call once a GlovePacket has actually arrived. Raises if they disagree --
        that means the advertised-name hint and the firmware's compiled-in GLOVE_ID
        are out of sync for this physical device.
        """
        if observed_role is None:
            return
        registered = self.role_of(address)
        if registered is not None and registered != observed_role:
            raise GloveRoleConflict(
                f"{address} is registered as {registered!r} but its packets report "
                f"glove_id -> {observed_role!r}; firmware GLOVE_ID and the registry disagree"
            )

    def as_dict(self) -> dict[str, str]:
        return dict(self._by_address)
