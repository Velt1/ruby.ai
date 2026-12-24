"""Tests for sharing the graphics card with a paired PC."""

import io
import json
import subprocess
import threading
import time
from pathlib import Path

import pytest

from ruby_ai import remote
from ruby_ai.bridge import BridgeEmitter, run_bridge_command
from ruby_ai.ffmpeg import probe_video, require_binary


def _clip(path: Path, seconds: float = 1.0) -> Path:
    source = f"testsrc2=size=320x480:rate=12:duration={seconds}"
    subprocess.run(
        [require_binary("ffmpeg"), "-y", "-v", "error", "-f", "lavfi", "-i", source]
        + ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )
    return path


@pytest.fixture
def paired(tmp_path: Path, monkeypatch):
    """A running host and a client folder that is paired with it."""
    monkeypatch.setenv("RUBY_AI_CACHE_DIR", str(tmp_path / "client" / "models"))
    notes: list[dict] = []
    server, info = remote.start_host(
        tmp_path / "host", lambda kind, **data: notes.append(data), port=0
    )
    peer = remote.read_code(info["code"]) | {"addresses": ["127.0.0.1"]}
    remote._save_json(tmp_path / "client" / "remote" / "peer.json", peer)
    yield server.host, peer, notes
    server.host.stop()
    server.shutdown()
    server.server_close()


def _run(command: str, payload: dict) -> list[dict]:
    buffer = io.StringIO()
    run_bridge_command(command, payload, emitter=BridgeEmitter(buffer))
    return [json.loads(line) for line in buffer.getvalue().splitlines()]


def _payload(source: Path, **extra) -> dict:
    config = {"max_short_edge": 160, "x264_preset": "ultrafast"}
    return {
        "job_id": "job-1",
        "remote": True,
        "input_path": str(source),
        "preset": "passthrough",
        "config": config,
    } | extra


def test_export_and_preview_run_on_paired_pc(tmp_path: Path, paired, monkeypatch) -> None:
    host, _, notes = paired
    monkeypatch.setattr(remote, "CHUNK_BYTES", 10_000)  # Many pieces instead of one.
    source = _clip(tmp_path / "Mein Clip ä.mp4")

    events = _run("enhance", _payload(source))
    assert events[-1]["type"] == "completed", events[-1]
    result = events[-1]["result"]
    output = tmp_path / "Mein Clip ä_ruby_passthrough.mp4"
    assert Path(result["output_path"]) == output
    assert probe_video(output).frame_count == 12
    assert result["frames_processed"] == 12
    assert Path(result["before_video_path"]).is_file()
    assert {event["job_id"] for event in events} == {"job-1"}
    assert any(event["type"] == "progress" for event in events)
    assert not host.jobs and not any(host.work.iterdir())
    assert notes[-1]["state"] == "completed"
    assert not list(tmp_path.glob("*.part"))

    uploads = len([e for e in events if e.get("stage") == "upload"])
    events = _run("preview", _payload(source, duration_sec=0.5))
    assert events[-1]["type"] == "completed", events[-1]
    result = events[-1]["result"]
    assert Path(result["after_frame_png"]).is_file()
    assert Path(result["artifacts"]["enhanced"]["path"]).is_file()
    assert "remote:/" not in json.dumps(result)
    assert str(host.root) not in json.dumps(events)
    assert uploads > 1
    assert not [e for e in events if e.get("stage") == "upload"], "video was sent twice"


def test_strangers_and_unsafe_requests_are_refused(tmp_path: Path, paired) -> None:
    host, peer, _ = paired
    with pytest.raises(remote.RemoteError, match="lehnt die Verbindung ab"):
        remote.RemoteClient(peer | {"key": "00" * 32}).hello()

    client = remote.RemoteClient(peer)
    for path in ("/inputs/..%2f..%2fx.mp4?size=1", f"/inputs/{'a' * 64}.exe?size=1"):
        with pytest.raises(remote.RemoteError):
            client.call("POST", path)

    playlist = tmp_path / "list.mp4"
    playlist.write_text("#EXTM3U\nfile:///C:/secret.txt")
    with pytest.raises(remote.RemoteError, match="kein unterstütztes Video"):
        client.upload(playlist, lambda _percent: None)

    with pytest.raises(remote.RemoteError, match="Eigene KI-Modelle"):
        remote.checked_payload({"preset": "fast", "config": {"model": "C:/evil.pth"}})
    clean = remote.checked_payload(
        {
            "preset": "fast",
            "output_path": "C:/Windows/x",
            "config": {"allow_unsafe_pickle": True, "device": "cpu"},
        }
    )
    assert clean == {"preset": "fast", "config": {}}


def test_signed_request_cannot_be_replayed(paired) -> None:
    host, _, _ = paired
    assert host.fresh("a" * 32, time.time())
    assert not host.fresh("a" * 32, time.time())
    assert not host.fresh("b" * 32, time.time() - 3600)


def test_different_clocks_are_corrected(paired) -> None:
    _, peer, _ = paired
    client = remote.RemoteClient(peer)
    client._skew = -7200
    assert client.hello()["protocol"] == remote.PROTOCOL
    assert abs(client._skew) < 5


def test_interrupted_upload_continues(tmp_path: Path, paired, monkeypatch) -> None:
    host, peer, _ = paired
    monkeypatch.setattr(remote, "CHUNK_BYTES", 10_000)
    source = _clip(tmp_path / "clip.mp4")

    class Stop(Exception):
        pass

    def stop_later(percent: int) -> None:
        if percent > 30:
            raise Stop

    with pytest.raises(Stop):
        remote.RemoteClient(peer).upload(source, stop_later)
    seen: list[int] = []
    name = remote.RemoteClient(peer).upload(source, seen.append)
    assert seen[0] > 30
    assert (host.inputs / name).read_bytes() == source.read_bytes()


def test_cancel_and_lost_client_stop_the_export(tmp_path: Path, paired, monkeypatch) -> None:
    host, peer, _ = paired
    source = _clip(tmp_path / "long.mp4", seconds=60)
    config = {"max_short_edge": 1080, "x264_preset": "veryslow", "codec": "libx264"}

    for number, stop in enumerate(("cancel", "lost")):
        payload = _payload(source, job_id=f"job-{number}", config=config)
        events: list[dict] = []
        thread = threading.Thread(target=lambda: events.extend(_run("enhance", payload)))  # noqa: B023
        thread.start()
        deadline = time.monotonic() + 40
        while not (found := [j for j in list(host.jobs.values()) if j.active and j.progress]):
            assert time.monotonic() < deadline, events
            time.sleep(0.05)
        job = found[0]
        if stop == "cancel":
            _run("remote_cancel", {"job_id": payload["job_id"]})
        else:
            monkeypatch.setattr(remote, "_LOST_CLIENT_SEC", -1.0)
            host.watch()
        thread.join(timeout=20)
        assert job.state == "cancelled"
        assert job.process is not None and job.process.wait(timeout=10) != 0
        assert events[-1]["type"] == "error"


def test_unreachable_host_is_explained(paired) -> None:
    _, peer, _ = paired
    with pytest.raises(remote.RemoteError, match="nicht erreichbar"):
        remote.RemoteClient(peer | {"port": 9}).hello()


def test_pairing_codes(tmp_path: Path) -> None:
    code = remote.make_code("PC", ["100.64.0.1"], 5, "ab" * 32)
    assert remote.read_code(f" {code[:30]}\n{code[30:]} ")["name"] == "PC"
    for wrong in ("", "hallo", code[:-9], "ruby-e30"):
        with pytest.raises(remote.RemoteError):
            remote.read_code(wrong)
    assert remote._is_private("100.113.1.2") and remote._is_private("::ffff:192.168.1.5")
    assert not remote._is_private("8.8.8.8")


def test_only_one_export_at_a_time(tmp_path: Path) -> None:
    lock = tmp_path / "export.lock"
    waited: list[bool] = []
    entered = threading.Event()

    def second() -> None:
        with remote.gpu_turn(lock, lambda: waited.append(True)):
            entered.set()

    with remote.gpu_turn(lock, lambda: waited.append(False)):
        thread = threading.Thread(target=second)
        thread.start()
        assert not entered.wait(1)
    assert entered.wait(5)
    thread.join()
    assert waited == [True]
