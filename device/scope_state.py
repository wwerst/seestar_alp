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
    """Shared physical limits require an explicit opt-in on multi-mount sites."""
    path = Path(default)
    private = path.with_stem(f"{path.stem}.{scope_key(telescope_id)}")
    cfg = scope_config(telescope_id)
    if private.is_file():
        return private
    if not cfg:
        return path if not Config.seestars else private
    if cfg.get("use_shared_limits") is True:
        return path
    selected = scope_path(path, telescope_id)
    if not selected.is_file():
        raise ValueError(
            f"Missing travel limits for telescope {telescope_id}: {selected.name}"
        )
    return selected


def observer_site(telescope_id, *, alt_m=None):
    """Resolve one observer without modifying other devices' startup defaults."""
    import math
    from scripts.trajectory.observer import build_site
    from device import telescope

    cfg = scope_config(telescope_id)
    try:
        frame = telescope.get_seestar_device(int(telescope_id)).site_altaz_frame
    except (KeyError, AttributeError):
        frame = None
    if frame is not None:
        lat, lon, height = frame.lat.deg, frame.lon.deg, frame.height.to_value("m")
        if alt_m is not None and "init_alt" not in cfg:
            # Older startup routines always populated a nominal 10 m. Prefer
            # a measured height from the saved observer over that placeholder.
            height = alt_m
    else:
        lat = cfg.get("init_lat", Config.init_lat)
        lon = cfg.get("init_long", Config.init_long)
        height = cfg.get("init_alt", 10 if alt_m is None else alt_m)
    lat, lon, height = map(float, (lat, lon, height))
    if not (-90 <= lat <= 90 and -180 <= lon <= 180 and math.isfinite(height)):
        raise ValueError("Invalid observer site")
    return build_site(lat_deg=lat, lon_deg=lon, alt_m=height)
