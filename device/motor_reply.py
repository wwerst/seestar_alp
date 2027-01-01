"""Interpret motor RPC acknowledgements after either mount transport unwraps them."""

from __future__ import annotations


def motion_reply_ok(response: object) -> bool:
    """Accept an explicit success only, including a JSON-RPC null result.

    Both transports can return None for a disconnect. The synchronous driver
    can also return the original command with timeout text in its result.
    Neither means the mount accepted (or rejected) the command.
    """
    if not isinstance(response, dict):
        return False
    if response.get("error") is not None or response.get("code", 0) != 0:
        return False
    if "result" not in response:
        return "code" in response
    result = response["result"]
    if result is None or result is True:
        return True
    if isinstance(result, str):
        return result.strip().lower() in ("ok", "success")
    if isinstance(result, dict):
        return result.get("error") is None and result.get("code", 0) == 0
    return result is not False and result == 0
