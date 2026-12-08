"""MeshTender TX relay, protocol v1, for a stock companion radio.

Port of MeshTender/MeshCore ``src/helpers/MeshTenderTx.h``. MeshTender
publishes a signed frame to ``meshtender/v1/<KEY>/tx``; we check it and transmit
the packet unchanged with the companion ``CMD_SEND_RAW_PACKET`` (firmware
1.17+), then answer on ``meshtender/v1/<KEY>/txresult``.

Frame layout (little-endian):
  0   1   version = 0x01
  1   1   flags = 0x00
  2   4   request id (echoed in the result)
  6   4   timestamp, Unix seconds
  10  32  signer public key (MeshTender's server identity)
  42  1   packet length N, 1..255
  43  N   raw MeshCore packet
  43+N 64 Ed25519 signature over "MTTX" + target public key + frame[0 : 43+N]

The firmware accepts any ACL admin as signer. A companion has no ACL, so the
signer must be the configured MeshTender server key instead.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque

from meshcore import EventType
from nacl.exceptions import BadSignatureError
from nacl.signing import VerifyKey

logger = logging.getLogger(__name__)

# MeshTender's production server key (MESHTENDER_SERVER_PUBKEY in its firmware build).
DEFAULT_SERVER_KEY = "a5ed2cccad241b25fb5f78213494a84ab6246dc9560f027c71f6cd377b5d78df"

_VERSION = 1
_HEADER_LEN = 43
_SIG_LEN = 64
_MAX_SKEW_SECS = 60
_REPLAY_RING_SIZE = 64
_REPLAY_PREFIX_LEN = 8

_CMD_SEND_RAW_PACKET = 65
_TX_PRIORITY = 1  # same priority the MeshTender firmware relay uses
_ERR_CODE_TABLE_FULL = 3
_SEND_TIMEOUT_SECS = 10


def tx_topic(pubkey_hex: str) -> str:
    return f"meshtender/v1/{pubkey_hex}/tx"


def txresult_topic(pubkey_hex: str) -> str:
    return f"meshtender/v1/{pubkey_hex}/txresult"


def new_replay_ring() -> deque[bytes]:
    """The first 8 bytes of the last 64 transmitted signatures."""
    return deque(maxlen=_REPLAY_RING_SIZE)


def peek_request_id(buf: bytes) -> int:
    """The request id, if the frame is long enough to carry one, so even a
    rejected frame is answered with the id MeshTender chose."""
    return int.from_bytes(buf[2:6], "little") if len(buf) >= 6 else 0


def check_frame(
    buf: bytes,
    target_key: bytes,
    server_key: bytes,
    now: int,
    seen: deque[bytes],
) -> tuple[str, bytes, bytes]:
    """Run the protocol checks in order. Returns ``(code, packet, signature)``.

    ``code`` is one of the protocol's txresult error codes, or ``"ok"``.
    Does not record the signature: add it to ``seen`` once the packet is sent.
    """
    if len(buf) < _HEADER_LEN:
        return "bad_frame", b"", b""
    n = buf[_HEADER_LEN - 1]
    if n == 0 or len(buf) != _HEADER_LEN + n + _SIG_LEN:
        return "bad_frame", b"", b""
    if buf[0] != _VERSION:
        return "unsupported_version", b"", b""
    if buf[1] != 0:
        return "bad_frame", b"", b""

    # The host clock is always treated as synced, so there is no clock_unsynced.
    timestamp = int.from_bytes(buf[6:10], "little")
    if abs(timestamp - now) > _MAX_SKEW_SECS:
        return "stale", b"", b""

    signer = buf[10:42]
    if signer != server_key:
        return "not_admin", b"", b""

    body = buf[: _HEADER_LEN + n]
    sig = buf[_HEADER_LEN + n :]
    try:
        VerifyKey(signer).verify(b"MTTX" + target_key + body, sig)
    except BadSignatureError:
        return "bad_signature", b"", b""

    if sig[:_REPLAY_PREFIX_LEN] in seen:
        return "replay", b"", b""

    return "ok", buf[_HEADER_LEN : _HEADER_LEN + n], sig


def format_result(request_id: int, code: str) -> dict:
    if code == "ok":
        return {"v": 1, "id": request_id, "ok": True}
    return {"v": 1, "id": request_id, "ok": False, "error": code}


async def _transmit(packet: bytes) -> str:
    """Send the packet unchanged through the radio. Returns a txresult code."""
    from app.radio import RadioOperationError
    from app.services.radio_runtime import radio_runtime as radio_manager

    if not radio_manager.is_connected:
        return "busy"
    try:
        async with asyncio.timeout(_SEND_TIMEOUT_SECS):
            async with radio_manager.radio_operation("meshtender_tx") as mc:
                event = await mc.commands.send(
                    bytes([_CMD_SEND_RAW_PACKET, _TX_PRIORITY]) + packet,
                    [EventType.OK, EventType.ERROR],
                )
    except (TimeoutError, RadioOperationError):
        return "busy"
    if event.type == EventType.OK:
        return "ok"
    # Firmware without CMD_SEND_RAW_PACKET answers ERR_CODE_UNSUPPORTED_CMD, reported as bad_packet.
    if (event.payload or {}).get("error_code") == _ERR_CODE_TABLE_FULL:
        return "busy"
    return "bad_packet"


async def relay_frame(buf: bytes, target_key: bytes, server_key: bytes, seen: deque[bytes]) -> dict:
    """Check one TX frame, transmit it if it passes, and return the txresult payload."""
    request_id = peek_request_id(buf)
    now = int(time.time())
    if len(buf) >= 10:
        logger.debug(
            "MeshTender: request %d, %d bytes, frame time %+ds from ours",
            request_id,
            len(buf),
            int.from_bytes(buf[6:10], "little") - now,
        )
    code, packet, sig = check_frame(buf, target_key, server_key, now, seen)
    if code == "ok":
        code = await _transmit(packet)
        if code == "ok":
            seen.append(sig[:_REPLAY_PREFIX_LEN])
    logger.info("MeshTender: request %d -> %s", request_id, code)
    return format_result(request_id, code)
