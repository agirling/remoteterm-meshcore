"""Tests for the MeshTender TX relay (protocol v1)."""

import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from meshcore import EventType
from nacl.signing import SigningKey

from app.fanout import meshtender

SERVER = SigningKey(b"\x01" * 32)
SERVER_KEY = bytes(SERVER.verify_key)
TARGET_KEY = b"\x22" * 32
PACKET = bytes([0x15, 0x00]) + b"hello"


def make_frame(
    *,
    packet: bytes = PACKET,
    ts: int | None = None,
    signer: SigningKey = SERVER,
    target: bytes = TARGET_KEY,
    version: int = 1,
    request_id: int = 0x01020304,
) -> bytes:
    ts = int(time.time()) if ts is None else ts
    body = (
        bytes([version, 0])
        + request_id.to_bytes(4, "little")
        + ts.to_bytes(4, "little")
        + bytes(signer.verify_key)
        + bytes([len(packet)])
        + packet
    )
    return body + signer.sign(b"MTTX" + target + body).signature


def check(frame: bytes, seen=None, now: int | None = None) -> str:
    seen = meshtender.new_replay_ring() if seen is None else seen
    now = int(time.time()) if now is None else now
    return meshtender.check_frame(frame, TARGET_KEY, SERVER_KEY, now, seen)[0]


def test_valid_frame_passes_and_returns_packet():
    code, packet, sig = meshtender.check_frame(
        make_frame(), TARGET_KEY, SERVER_KEY, int(time.time()), meshtender.new_replay_ring()
    )
    assert (code, packet, len(sig)) == ("ok", PACKET, 64)


def test_rejections_in_protocol_order():
    now = int(time.time())
    frame = make_frame()
    assert check(frame[:42]) == "bad_frame"
    assert check(frame[:-1]) == "bad_frame"
    assert check(frame + b"\x00") == "bad_frame"
    assert check(make_frame(version=2)) == "unsupported_version"
    assert check(frame[:1] + b"\x01" + frame[2:]) == "bad_frame"  # flags
    assert check(make_frame(ts=now - 61), now=now) == "stale"
    assert check(make_frame(ts=now + 61), now=now) == "stale"
    assert check(make_frame(ts=now - 60), now=now) == "ok"
    assert check(make_frame(signer=SigningKey(b"\x02" * 32))) == "not_admin"
    assert check(make_frame(target=b"\x33" * 32)) == "bad_signature"
    tampered = bytearray(frame)
    tampered[44] ^= 0xFF
    assert check(bytes(tampered)) == "bad_signature"


def test_peek_request_id_and_result_format():
    assert meshtender.peek_request_id(make_frame(request_id=77)) == 77
    assert meshtender.peek_request_id(b"\x01\x00") == 0
    assert meshtender.format_result(5, "ok") == {"v": 1, "id": 5, "ok": True}
    assert meshtender.format_result(5, "stale") == {"v": 1, "id": 5, "ok": False, "error": "stale"}


def _fake_radio(event):
    mc = SimpleNamespace(commands=SimpleNamespace(send=AsyncMock(return_value=event)))

    @asynccontextmanager
    async def radio_operation(name, **kwargs):
        yield mc

    return SimpleNamespace(is_connected=True, radio_operation=radio_operation), mc


async def test_relay_transmits_raw_packet_and_blocks_replay():
    radio, mc = _fake_radio(SimpleNamespace(type=EventType.OK, payload={}))
    seen = meshtender.new_replay_ring()
    frame = make_frame(request_id=9)
    with patch("app.services.radio_runtime.radio_runtime", radio):
        first = await meshtender.relay_frame(frame, TARGET_KEY, SERVER_KEY, seen)
        second = await meshtender.relay_frame(frame, TARGET_KEY, SERVER_KEY, seen)
    assert first == {"v": 1, "id": 9, "ok": True}
    assert second == {"v": 1, "id": 9, "ok": False, "error": "replay"}
    mc.commands.send.assert_awaited_once()
    assert mc.commands.send.await_args.args[0] == bytes([65, 1]) + PACKET


@pytest.mark.parametrize(
    ("error_code", "expected"), [(3, "busy"), (6, "bad_packet"), (1, "bad_packet")]
)
async def test_relay_maps_radio_errors_and_allows_retry(error_code, expected):
    radio, _ = _fake_radio(
        SimpleNamespace(type=EventType.ERROR, payload={"error_code": error_code})
    )
    seen = meshtender.new_replay_ring()
    with patch("app.services.radio_runtime.radio_runtime", radio):
        result = await meshtender.relay_frame(make_frame(), TARGET_KEY, SERVER_KEY, seen)
    assert result["error"] == expected
    assert len(seen) == 0  # a frame that was not sent may be retried


async def test_relay_reports_busy_when_radio_disconnected():
    with patch("app.services.radio_runtime.radio_runtime", SimpleNamespace(is_connected=False)):
        result = await meshtender.relay_frame(
            make_frame(), TARGET_KEY, SERVER_KEY, meshtender.new_replay_ring()
        )
    assert result["error"] == "busy"


async def test_community_publisher_relays_tx_frames():
    import aiomqtt

    from app.fanout.community_mqtt import CommunityMqttPublisher

    topic = meshtender.tx_topic(TARGET_KEY.hex().upper())
    frame = make_frame(request_id=3)
    messages = [
        aiomqtt.Message(topic, frame, qos=1, retain=True, mid=1, properties=None),
        aiomqtt.Message(topic, frame, qos=1, retain=False, mid=2, properties=None),
    ]

    async def iterate():
        for m in messages:
            yield m

    client = SimpleNamespace(subscribe=AsyncMock(return_value=[1]), messages=iterate())
    publisher = CommunityMqttPublisher()
    publisher._client = client
    publisher.publish = AsyncMock()
    settings = SimpleNamespace(
        community_mqtt_meshtender_tx=True,
        community_mqtt_meshtender_server_key=SERVER_KEY.hex(),
    )
    relay = AsyncMock(return_value={"v": 1, "id": 3, "ok": True})
    with (
        patch("app.keystore.get_public_key", return_value=TARGET_KEY),
        patch("app.fanout.meshtender.relay_frame", relay),
    ):
        await publisher._start_meshtender(settings)
        await publisher._meshtender_task

    client.subscribe.assert_awaited_once_with(topic, qos=1)
    relay.assert_awaited_once()  # the retained frame was dropped
    assert relay.await_args.args[:3] == (frame, TARGET_KEY, SERVER_KEY)
    publisher.publish.assert_awaited_once_with(
        meshtender.txresult_topic(TARGET_KEY.hex().upper()), {"v": 1, "id": 3, "ok": True}
    )


async def test_community_publisher_relay_off_by_default():
    from app.fanout.community_mqtt import CommunityMqttPublisher

    client = SimpleNamespace(subscribe=AsyncMock())
    publisher = CommunityMqttPublisher()
    publisher._client = client
    with patch("app.keystore.get_public_key", return_value=TARGET_KEY):
        await publisher._start_meshtender(SimpleNamespace())
    client.subscribe.assert_not_awaited()
    assert publisher._meshtender_task is None


async def test_community_publisher_logs_refused_subscription(caplog):
    from app.fanout.community_mqtt import CommunityMqttPublisher

    client = SimpleNamespace(subscribe=AsyncMock(return_value=[0x80]))
    publisher = CommunityMqttPublisher()
    publisher._client = client
    settings = SimpleNamespace(community_mqtt_meshtender_tx=True)
    with patch("app.keystore.get_public_key", return_value=TARGET_KEY):
        await publisher._start_meshtender(settings)
    assert publisher._meshtender_task is None
    assert "broker refused the MeshTender subscription" in caplog.text
