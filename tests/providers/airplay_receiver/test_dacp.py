"""Unit tests for DACP remote control of the AirPlay client."""

from __future__ import annotations

import asyncio
from typing import Any, Self, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from music_assistant_models.enums import SourceControl
from music_assistant_models.errors import UnsupportedFeaturedException
from music_assistant_models.media_items import AudioSource, ProviderMapping
from music_assistant_models.streamdetails import StreamMetadata

from music_assistant.providers.airplay_receiver import AirPlayReceiverProvider
from music_assistant.providers.airplay_receiver.dacp import (
    DacpRemote,
    DacpUnavailableError,
    volume_steps,
)
from music_assistant.providers.airplay_receiver.provider import _ReceiverDaemon
from tests.common import use_queue_id_binding


def test_volume_steps() -> None:
    """Steps follow the 16-step AirPlay scale, with mute counting as the bottom."""
    assert volume_steps(-144.0, 50) == 8
    assert volume_steps(-15.0, 25) == -4
    assert volume_steps(-22.5, 75) == 8
    assert volume_steps(-15.0, 50) == 0
    assert volume_steps(-7.5, 100) == 4
    assert volume_steps(0.0, 0) == -16


class _Response:
    def __init__(self, status: int) -> None:
        self.status = status

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


def _http(status: int = 200) -> MagicMock:
    http = MagicMock()
    http.get = MagicMock(return_value=_Response(status))
    return http


def _remote() -> DacpRemote:
    remote = DacpRemote()
    remote.update(dacp_id="A1B2C3D4E5F60718", active_remote="1234567890", client_ip="192.0.2.10")
    remote._address = ("192.0.2.10", 50001)
    return remote


async def test_send_uses_active_remote_header() -> None:
    """A command is a GET to /ctrl-int/1/<command> carrying the session's Active-Remote."""
    http = _http()
    await _remote().send(MagicMock(), http, "playpause")
    url = http.get.call_args.args[0]
    assert url == "http://192.0.2.10:50001/ctrl-int/1/playpause"
    assert http.get.call_args.kwargs["headers"] == {"Active-Remote": "1234567890"}


async def test_new_dacp_id_forgets_the_resolved_address() -> None:
    """A new session may come from another device: resolve its service again."""
    remote = _remote()
    remote.update(dacp_id="B2C3D4E5F6071829")
    assert remote._address is None


async def test_set_volume_walks_in_steps_and_marks_echo() -> None:
    """The volume is reached with relative steps, re-read from the client's reports."""
    remote = _remote()
    remote.airplay_volume = -144.0
    sent: list[str] = []

    async def _send(_zc: Any, _http: Any, command: str) -> None:
        sent.append(command)
        # the client reports each step back, as iOS does
        current = remote.airplay_volume
        current = -30.0 if current is None or current < -30 else current
        remote.airplay_volume = current + (1.875 if command == "volumeup" else -1.875)

    with (
        patch.object(remote, "send", side_effect=_send),
        patch("music_assistant.providers.airplay_receiver.dacp.asyncio.sleep", AsyncMock()),
    ):
        await remote.set_volume(MagicMock(), MagicMock(), 50)
    assert sent == ["volumeup"] * 8
    assert remote.airplay_volume == -15.0
    assert remote.volume_echo


def _provider_with_daemon() -> tuple[AirPlayReceiverProvider, Any]:
    """Return a provider with one receiver, whose client streams to player-a."""
    prov = AirPlayReceiverProvider.__new__(AirPlayReceiverProvider)
    prov.logger = MagicMock()
    prov.config = MagicMock(instance_id="airplay_receiver")
    prov.mass = MagicMock()
    prov.mass.players.cmd_stop = AsyncMock()
    prov.mass.players.cmd_volume_set = AsyncMock()
    prov.mass.players.deselect_source = AsyncMock()
    prov.mass.players.pause_audio_source = AsyncMock()
    prov.mass.players.resolve_player_id = lambda player_id: player_id
    prov.mass.player_queues.play_media = AsyncMock()
    use_queue_id_binding(prov.mass.player_queues)
    prov.mass.create_task = asyncio.ensure_future
    prov._write_silence_to_unblock_stream = AsyncMock()  # type: ignore[method-assign]
    daemon = _ReceiverDaemon(
        player_id="player-a",
        safe_player_id="player_a",
        airplay_name="Kitchen",
        port=7000,
        audio_pipe=MagicMock(),
        metadata_pipe=MagicMock(),
        config_file="",
        audio_source=AudioSource(
            item_id="player-a",
            provider="airplay_receiver",
            name="AirPlay",
            provider_mappings={
                ProviderMapping(
                    item_id="player-a",
                    provider_domain="airplay_receiver",
                    provider_instance="airplay_receiver",
                )
            },
        ),
        stream_metadata=StreamMetadata(title="AirPlay"),
    )
    daemon.client_active = True
    daemon.in_use_by_player = daemon.active_player_id = "player-a"
    daemon.first_volume_event_received = True
    prov._daemons = {"player-a": daemon}
    for item in (
        {"dacp_id": "A1B2C3D4E5F60718"},
        {"active_remote": "1234567890"},
        {"client_ip": "192.0.2.10"},
    ):
        prov._on_metadata_update(daemon, item)
    return prov, daemon


def _played(prov: AirPlayReceiverProvider) -> list[str]:
    """Return the players the source was started on."""
    play_media = cast("AsyncMock", prov.mass.player_queues.play_media)
    return [x.args[0] for x in play_media.await_args_list]


async def _settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


async def test_controls_are_offered_while_the_client_has_a_remote() -> None:
    """The source can be paused and skipped from the client's DACP ids on, until it leaves."""
    prov, daemon = _provider_with_daemon()
    assert daemon.dacp.client_ip == "192.0.2.10"
    assert daemon.audio_source.can_play_pause
    assert daemon.audio_source.can_next_previous
    refresh = cast("MagicMock", prov.mass.players.audio_sources.refresh)
    refresh.assert_called_once_with("player-a", daemon.audio_source)

    prov._handle_play_state_change(daemon, "stopped")
    await _settle()
    assert not daemon.audio_source.can_play_pause
    assert not daemon.audio_source.can_next_previous


@pytest.mark.parametrize(
    ("action", "command"),
    [(SourceControl.NEXT, "nextitem"), (SourceControl.PREVIOUS, "previtem")],
)
async def test_skip_is_sent_to_the_client(action: SourceControl, command: str) -> None:
    """Next and previous reach the client under their DACP names."""
    prov, daemon = _provider_with_daemon()
    with patch.object(daemon.dacp, "send", AsyncMock()) as send:
        await prov.on_source_control("player-a", action)
    assert send.await_args is not None
    assert send.await_args.args[2] == command


@pytest.mark.parametrize("answers", [True, False])
async def test_play_after_a_stop_starts_the_player_again(answers: bool) -> None:
    """The client streams on after a stop of the player, so a play has to start the player."""
    prov, daemon = _provider_with_daemon()
    daemon.in_use_by_player = None
    error = None if answers else DacpUnavailableError("gone")
    with patch.object(daemon.dacp, "send", AsyncMock(side_effect=error)) as send:
        await prov.on_source_control("player-a", SourceControl.PLAY)
        await _settle()
    # the client may have paused since
    assert [x.args[2] for x in send.await_args_list] == ["play"]
    assert _played(prov) == ["player-a"]


async def test_play_of_a_paused_client_waits_for_its_resume() -> None:
    """The resume the client reports starts the player, once."""
    prov, daemon = _provider_with_daemon()
    daemon.remote_paused = True
    daemon.paused_player_id = "player-a"
    daemon.in_use_by_player = None

    async def _send(*_args: Any) -> None:
        prov._handle_play_state_change(daemon, "resumed")
        await _settle()

    with patch.object(daemon.dacp, "send", side_effect=_send):
        await prov.on_source_control("player-a", SourceControl.PLAY)
    await _settle()
    assert _played(prov) == ["player-a"]


async def test_play_without_the_paused_client_releases_the_source() -> None:
    """A client that left for good must not keep the player from its own queue."""
    prov, daemon = _provider_with_daemon()
    daemon.remote_paused = True
    daemon.paused_player_id = "player-a"
    daemon.in_use_by_player = None
    prov._handle_play_state_change(daemon, "stopped")
    deselect = cast("AsyncMock", prov.mass.players.deselect_source)
    deselect.assert_not_awaited()
    with (
        patch.object(daemon.dacp, "send", AsyncMock(side_effect=DacpUnavailableError("gone"))),
        pytest.raises(UnsupportedFeaturedException),
    ):
        await prov.on_source_control("player-a", SourceControl.PLAY)
    await _settle()
    deselect.assert_awaited_once()
    assert deselect.await_args is not None
    assert deselect.await_args.args[0] == "player-a"


@pytest.mark.parametrize("while_sending", [True, False])
async def test_stop_that_overtakes_a_pause_is_no_pause(while_sending: bool) -> None:
    """The session end that follows releases the source, there is no paused player to keep."""
    prov, daemon = _provider_with_daemon()

    async def _send(*_args: Any) -> None:
        if while_sending:
            daemon.in_use_by_player = None

    with patch.object(daemon.dacp, "send", side_effect=_send):
        await prov.on_source_control("player-a", SourceControl.PAUSE)
    daemon.in_use_by_player = None
    await _settle()
    prov._handle_play_state_change(daemon, "stopped")
    await _settle()
    cast("AsyncMock", prov.mass.players.deselect_source).assert_awaited_once()


async def test_source_selected_elsewhere_while_paused_ends_with_the_client() -> None:
    """Another player takes the paused source: it is stopped once the client leaves."""
    prov, daemon = _provider_with_daemon()
    daemon.remote_paused = True
    daemon.paused_player_id = "player-a"
    daemon.in_use_by_player = None
    cast("MagicMock", prov.mass.players.audio_sources.get).return_value.paused = False
    await prov.on_source_selected("player-a", "player-b", "player-b", "session-b")
    prov._handle_play_state_change(daemon, "stopped")
    await _settle()
    cast("AsyncMock", prov.mass.players.cmd_stop).assert_awaited_once_with("player-b")
    assert daemon.in_use_by_player is None


async def test_paused_player_that_reopens_its_stream_stays_paused() -> None:
    """A speaker that requests the stream again is no new selection: the resume still plays."""
    prov, daemon = _provider_with_daemon()
    daemon.paused_player_id = "player-a"
    daemon.in_use_by_player = None
    cast("MagicMock", prov.mass.players.audio_sources.get).return_value.paused = True
    await prov.on_source_selected("player-a", "player-a", "player-a", "session-2")
    await prov.on_source_unselected("player-a", "player-a", "session-2")
    prov._handle_play_state_change(daemon, "resumed")
    await _settle()
    assert _played(prov) == ["player-a"]


async def test_failed_play_of_a_connected_client_keeps_the_source() -> None:
    """The client is still there and can resume by itself, so its source stays."""
    prov, daemon = _provider_with_daemon()
    daemon.paused_player_id = "player-a"
    daemon.in_use_by_player = None
    with (
        patch.object(daemon.dacp, "send", AsyncMock(side_effect=DacpUnavailableError("gone"))),
        pytest.raises(UnsupportedFeaturedException),
    ):
        await prov.on_source_control("player-a", SourceControl.PLAY)
    await _settle()
    cast("AsyncMock", prov.mass.players.deselect_source).assert_not_awaited()


async def test_volume_change_after_the_session_is_not_sent() -> None:
    """Without a session no report tells how far the steps got: leave the client alone."""
    prov, daemon = _provider_with_daemon()
    prov._on_metadata_update(daemon, {"volume": 50, "airplay_volume": -15.0})
    assert daemon.dacp.airplay_volume == -15.0
    daemon.remote_paused = True
    daemon.paused_player_id = "player-a"
    prov._handle_play_state_change(daemon, "stopped")
    assert daemon.dacp.airplay_volume is None
    with patch.object(daemon.dacp, "set_volume", AsyncMock()) as set_volume:
        await prov.on_volume_change("player-a", 60)
        await _settle()
    set_volume.assert_not_awaited()


async def test_slow_player_does_not_send_the_client_its_own_volumes_back() -> None:
    """Reports queue up at a slow player, and each one it applies is the client's own."""
    prov, daemon = _provider_with_daemon()
    lock = asyncio.Lock()

    async def _volume_set(_player_id: str, volume: int) -> None:
        async with lock:
            await prov.on_volume_change("player-a", volume)
            await asyncio.sleep(0)

    prov.mass.players.cmd_volume_set = AsyncMock(side_effect=_volume_set)  # type: ignore[method-assign]
    with patch.object(daemon.dacp, "set_volume", AsyncMock()) as set_volume:
        for volume in (54, 58, 62):
            prov._on_metadata_update(daemon, {"volume": volume, "airplay_volume": -12.0})
        for _ in range(4):
            await _settle()
        assert prov.mass.players.cmd_volume_set.await_count == 3
        set_volume.assert_not_awaited()
        # the same level, now set in Music Assistant
        await prov.on_volume_change("player-a", 54)
        await _settle()
        set_volume.assert_awaited_once()


async def test_echo_of_our_own_steps_does_not_move_the_player() -> None:
    """The client reports every step of a walk back, which is no change by its user."""
    prov, daemon = _provider_with_daemon()
    with patch.object(type(daemon.dacp), "volume_echo", new=True):
        prov._on_metadata_update(daemon, {"volume": 54, "airplay_volume": -13.8})
        await _settle()
    cast("AsyncMock", prov.mass.players.cmd_volume_set).assert_not_awaited()
    assert daemon.dacp.airplay_volume == -13.8


async def test_source_control_without_remote_is_unsupported() -> None:
    """A client that offered no DACP remote gets a clear error, not a silent no-op."""
    prov, daemon = _provider_with_daemon()
    daemon.dacp.clear()
    with pytest.raises(UnsupportedFeaturedException):
        await prov.on_source_control("player-a", SourceControl.PAUSE)


async def test_pause_pauses_the_player_without_waiting_for_the_flush() -> None:
    """A pause sent from MA shows the player paused at once, not after the flush delay."""
    prov, daemon = _provider_with_daemon()
    with patch.object(daemon.dacp, "send", AsyncMock()) as send:
        await prov.on_source_control("player-a", SourceControl.PAUSE)
    assert send.await_args is not None
    assert send.await_args.args[2] == "pause"
    task = daemon.pending_pause_task
    assert task is not None
    await asyncio.wait_for(task, timeout=1)
    pause = cast("AsyncMock", prov.mass.players.pause_audio_source)
    pause.assert_awaited_once_with("player-a", "player-a", "airplay_receiver")
    assert daemon.remote_paused
    assert daemon.paused_player_id == "player-a"
    # done, so the flush of a later pause on the phone is not blocked by it
    assert daemon.pending_pause_task is None


async def test_session_end_after_our_pause_keeps_the_player_paused() -> None:
    """After a pause over DACP the phone ends its session: the player and the remote stay."""
    prov, daemon = _provider_with_daemon()
    daemon.remote_paused = True
    daemon.paused_player_id = "player-a"
    daemon.in_use_by_player = None
    prov._clear_active_player = MagicMock()  # type: ignore[method-assign]
    prov._handle_play_state_change(daemon, "stopped")
    prov._clear_active_player.assert_not_called()
    cast("AsyncMock", prov.mass.players.cmd_stop).assert_not_awaited()
    assert not daemon.client_active
    assert daemon.audio_source.can_play_pause, "a play still reaches the client"
    assert daemon.dacp.available
    assert daemon.paused_player_id == "player-a"


@pytest.mark.parametrize("in_use_by_player", [None, "group-b"], ids=["closed", "reopened"])
async def test_new_session_after_our_pause_plays_on_the_paused_player(
    in_use_by_player: str | None,
) -> None:
    """
    PLAY over DACP after the session ended opens a new one, played on the paused player.

    :param in_use_by_player: The player holding a stream, if it reopened one while paused.
    """
    prov, daemon = _provider_with_daemon()
    daemon.remote_paused = True
    daemon.paused_player_id = "group-b"
    daemon.in_use_by_player = in_use_by_player
    prov._start_playback = AsyncMock()  # type: ignore[method-assign]
    with patch.object(daemon.dacp, "send", AsyncMock()) as send:
        await prov.on_source_control("player-a", SourceControl.PLAY)
    assert send.await_args is not None
    assert send.await_args.args[2] == "play"
    prov._handle_play_state_change(daemon, "playing")
    prov._start_playback.assert_called_once_with(daemon, "group-b")
    assert not daemon.remote_paused
    assert daemon.paused_player_id is None


async def test_client_stop_without_our_pause_releases_the_source() -> None:
    """A stop the client chose itself still ends everything, as before."""
    prov, daemon = _provider_with_daemon()
    prov._clear_active_player = MagicMock()  # type: ignore[method-assign]
    prov._handle_play_state_change(daemon, "stopped")
    prov._clear_active_player.assert_called_once_with(daemon)
    assert not daemon.dacp.available


async def test_send_falls_back_to_the_next_address() -> None:
    """An advertised address that does not answer is skipped for the next one."""
    remote = _remote()
    remote._address = None
    calls: list[str] = []

    def _get(url: str, **_kwargs: Any) -> _Response:
        calls.append(url)
        if "[2001:db8::9]" in url:
            raise OSError("connect failed")
        return _Response(200)

    http = MagicMock()
    http.get = MagicMock(side_effect=_get)
    candidates = [("[2001:db8::9]", 50002), ("192.0.2.10", 50002)]
    with patch.object(remote, "_lookup", AsyncMock(return_value=candidates)):
        await remote.send(MagicMock(), http, "play")
    assert calls == [
        "http://[2001:db8::9]:50002/ctrl-int/1/play",
        "http://192.0.2.10:50002/ctrl-int/1/play",
    ]
    assert remote._address == ("192.0.2.10", 50002)


def test_dacp_id_is_padded_to_16_hex_digits() -> None:
    """shairport-sync drops leading zeros, but the advertised service name keeps all 16."""
    remote = DacpRemote()
    remote.update(dacp_id="ABCDEF012345678")
    assert remote.dacp_id == "0ABCDEF012345678"


async def test_set_volume_without_a_client_report_does_nothing() -> None:
    """With the client's volume unknown, stepping from a guess could blast it: leave it alone."""
    remote = _remote()
    remote.airplay_volume = None
    with patch.object(remote, "send", AsyncMock()) as send:
        await remote.set_volume(MagicMock(), MagicMock(), 60)
    send.assert_not_awaited()


async def test_set_volume_coalesces_to_the_latest_target() -> None:
    """A change arriving during a walk retargets it instead of queueing a second walk."""
    remote = _remote()
    remote.airplay_volume = -30.0
    sent: list[str] = []

    async def _send(_zc: Any, _http: Any, command: str) -> None:
        sent.append(command)
        if len(sent) == 1:
            # the slider moved on while we were walking
            await remote.set_volume(MagicMock(), MagicMock(), 25)
        current = -30.0 if remote.airplay_volume is None else remote.airplay_volume
        remote.airplay_volume = current + (1.875 if command == "volumeup" else -1.875)

    with (
        patch.object(remote, "send", side_effect=_send),
        patch("music_assistant.providers.airplay_receiver.dacp.asyncio.sleep", AsyncMock()),
    ):
        # a second walk queued behind the first would wait on its lock for ever
        await asyncio.wait_for(remote.set_volume(MagicMock(), MagicMock(), 100), timeout=5)
    assert remote.airplay_volume == -22.5, "ends at the newest target (25 %)"


async def test_send_looks_the_service_up_again_when_the_cached_address_fails() -> None:
    """A remembered address that stops answering is replaced within the same command."""
    remote = _remote()
    remote._address = ("192.0.2.10", 50001)

    def _get(url: str, **_kwargs: Any) -> _Response:
        if "50001" in url:
            raise OSError("gone")
        return _Response(200)

    http = MagicMock()
    http.get = MagicMock(side_effect=_get)
    fresh = [("192.0.2.20", 50003)]
    with patch.object(remote, "_lookup", AsyncMock(return_value=fresh)):
        await remote.send(MagicMock(), http, "pause")
    assert remote._address == ("192.0.2.20", 50003)


async def test_release_forgets_our_pause() -> None:
    """Once the paused player lets go of the source, a PLAY has nothing left to resume."""
    prov, daemon = _provider_with_daemon()
    daemon.remote_paused = True
    daemon.paused_player_id = "player-a"
    daemon.client_active = False
    await prov.on_source_released("player-a", "player-b")
    assert daemon.remote_paused, "another player letting go changes nothing"
    await prov.on_source_released("player-a", "player-a")
    assert not daemon.remote_paused
    assert daemon.paused_player_id is None
    assert not daemon.dacp.available


async def test_resume_on_the_client_after_our_pause_plays_again() -> None:
    """Paused from MA, resumed on the phone within the same session: play the source again."""
    prov, daemon = _provider_with_daemon()
    daemon.remote_paused = True
    daemon.paused_player_id = "player-a"
    daemon.in_use_by_player = None
    prov._start_playback = AsyncMock()  # type: ignore[method-assign]
    prov._on_metadata_update(daemon, {"play_state": "resumed"})
    prov._start_playback.assert_called_once_with(daemon, "player-a")
    assert not daemon.remote_paused


async def test_set_volume_stops_when_the_session_ends_mid_walk() -> None:
    """The session ending during a walk (volume forgotten) ends the walk quietly."""
    remote = _remote()
    remote.airplay_volume = -30.0
    sent: list[str] = []

    async def _send(_zc: Any, _http: Any, command: str) -> None:
        sent.append(command)
        if len(sent) == 1:
            remote.clear()

    with (
        patch.object(remote, "send", side_effect=_send),
        patch("music_assistant.providers.airplay_receiver.dacp.asyncio.sleep", AsyncMock()),
    ):
        await remote.set_volume(MagicMock(), MagicMock(), 50)
    assert sent == ["volumeup"]


async def test_set_volume_stops_when_the_client_reports_nothing() -> None:
    """Steps repeated from a level that is not updated would run up to full volume."""
    remote = _remote()
    remote.airplay_volume = -15.0
    with (
        patch.object(remote, "send", AsyncMock()) as send,
        patch("music_assistant.providers.airplay_receiver.dacp.asyncio.sleep", AsyncMock()),
    ):
        await remote.set_volume(MagicMock(), MagicMock(), 60)
    assert [x.args[2] for x in send.await_args_list] == ["volumeup"] * 2


async def test_send_refused_by_the_client_is_an_error() -> None:
    """A client that answers with an error did not take the command."""
    with pytest.raises(DacpUnavailableError):
        await _remote().send(MagicMock(), _http(status=403), "pause")


async def test_lookup_tries_ipv4_first_then_the_streaming_address() -> None:
    """The addresses are ordered by how likely they answer, IPv6 ones in brackets."""
    remote = _remote()
    remote.client_ip = "2001:db8::9"
    info = MagicMock(port=50002)
    info.async_request = AsyncMock(return_value=True)
    info.parsed_addresses.return_value = ["2001:db8::1", "2001:db8::9", "192.0.2.10"]
    with patch(
        "music_assistant.providers.airplay_receiver.dacp.AsyncServiceInfo", return_value=info
    ) as service_info:
        addresses = await remote._lookup(MagicMock())
    assert service_info.call_args.args[1] == "iTunes_Ctrl_A1B2C3D4E5F60718._dacp._tcp.local."
    assert addresses == [
        ("192.0.2.10", 50002),
        ("[2001:db8::9]", 50002),
        ("[2001:db8::1]", 50002),
    ]


async def test_volume_change_does_not_wait_for_the_client() -> None:
    """MA sets the player's own volume only after this hook returns: the walk runs apart."""
    prov, daemon = _provider_with_daemon()
    release = asyncio.Event()

    async def _slow_walk(*_args: Any) -> None:
        await release.wait()

    with patch.object(daemon.dacp, "set_volume", side_effect=_slow_walk):
        await asyncio.wait_for(prov.on_volume_change("player-a", 40), timeout=1)
        release.set()
        await asyncio.sleep(0)


async def test_volume_change_during_a_walk_reaches_the_remote() -> None:
    """A player volume change while a walk runs is handed on (to retarget it), not dropped."""
    prov, daemon = _provider_with_daemon()
    with (
        patch.object(type(daemon.dacp), "volume_echo", new=True),
        patch.object(daemon.dacp, "set_volume", AsyncMock()) as set_volume,
    ):
        await prov.on_volume_change("player-a", 40)
        await asyncio.sleep(0)
    assert set_volume.await_args is not None
    assert set_volume.await_args.args[2] == 40
