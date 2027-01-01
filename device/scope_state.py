"""Resolve persistent data by configured mount identity, independent of UI order."""

import hashlib
from pathlib import Path

from device.config import Config


def scope_config(telescope_id):
    return next(
        (s for s in Config.seestars if int(s["device_num"]) == int(telescope_id)), {}
    )


def scope_key(telescope_id):
    scope = scope_config(telescope_id)
    # A stable hostname survives a DHCP renewal. A configured state_id also
    # survives hostname changes. Never splice config text into a filename.
    identity = (
        str(scope.get("state_id") or scope.get("ip_address") or "").strip().lower()
    )
    if not identity:
        # Unconfigured virtual devices have no physical identity.
        return f"device_{int(telescope_id)}"
    return "mount_" + hashlib.sha256(identity.encode()).hexdigest()[:20]


def scope_path(default, telescope_id):
    """Keep the legacy file for its original single device, even after renumbering.

    Never guess which of multiple devices owned an unmarked legacy file.
    New files always get a private name. Claim an existing file exclusively.
    """
    path = Path(default)
    key = scope_key(telescope_id)
    private = path.with_stem(f"{path.stem}.{key}")
    if private.exists():
        return private
    owner = path.with_suffix(path.suffix + ".owner")
    if path.exists() and len(Config.seestars) == 1 and scope_config(telescope_id):
        try:
            with owner.open("x", encoding="ascii") as file:
                file.write(key)
        except FileExistsError:
            pass
    if owner.exists() and owner.read_text(encoding="ascii") == key:
        return path
    return private


def limits_path(default, telescope_id):
    path = Path(default)
    private = path.with_stem(f"{path.stem}.{scope_key(telescope_id)}")
    return private if private.is_file() else path
