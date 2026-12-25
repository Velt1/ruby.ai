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


@pytest.fixture
def tailnet(paired, monkeypatch):
    """Treat this computer as a device in a Tailscale network."""
    host, peer, _ = paired
    monkeypatch.setattr(remote, "_TAILSCALE", remote.ipaddress.ip_network("127.0.0.0/8"))
    monkeypatch.setattr(remote, "DEFAULT_PORT", peer["port"])
    monkeypatch.setattr(
        remote,
        "tailscale_pcs",
        lambda: [
            {"name": "Bruder", "ip": "127.0.0.1", "online": True},
            {"name": "Aus", "ip": "127.0.0.9", "online": False},
        ],
    )
    notes: list[dict] = []
    host.notify = lambda kind, **data: notes.append(data) if kind == "host_access" else None
    return host, notes


def test_device_is_found_and_allowed_without_code(tmp_path: Path, tailnet) -> None:
    host, notes = tailnet
    pcs = remote.discover()["pcs"]
    assert [(pc["name"], pc["shares"]) for pc in pcs] == [("Bruder", True), ("Aus", False)]

    result: list[dict] = []
    root = tmp_path / "other"
    thread = threading.Thread(target=lambda: result.append(remote.pair_device(root, "127.0.0.1")))
    thread.start()
    deadline = time.monotonic() + 5
    while not notes:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    assert notes[-1]["requests"] == [{"ip": "127.0.0.1", "name": "Bruder"}]
    assert not result, "connected without permission"
    host.decide("allow", "127.0.0.1", "Bruder")
    thread.join(timeout=10)
    assert result and result[0]["key"] != host.key
    assert notes[-1] | {"firewall_blocked": None} == {
        "allowed": [{"ip": "127.0.0.1", "name": "Bruder"}],
        "requests": [],
        "firewall_blocked": None,
    }

    # The permission survives a restart and can be taken back for this device alone.
    again = remote.RemoteHost(host.root, host.key, lambda *_a, **_k: None)
    assert "127.0.0.1" in again.devices
    host.decide("remove", "127.0.0.1", "")
    with pytest.raises(remote.RemoteError, match="lehnt die Verbindung ab"):
        remote.RemoteClient(result[0]).hello()


def test_refused_device_is_told_so(tmp_path: Path, tailnet) -> None:
    host, _ = tailnet
    host.ask_for_access("127.0.0.1")
    host.decide("deny", "127.0.0.1", "")
    with pytest.raises(remote.RemoteError, match="abgelehnt"):
        remote.pair_device(tmp_path / "other", "127.0.0.1")
    assert not host.devices


def test_only_tailscale_devices_may_ask(tmp_path: Path, paired, monkeypatch) -> None:
    host, peer, _ = paired
    monkeypatch.setattr(remote, "DEFAULT_PORT", peer["port"])
    for method, path in (("POST", "/pair"), ("GET", "/about"), ("GET", "/hello")):
        with pytest.raises(OSError, match="unexpected answer"):
            remote._ask("127.0.0.1", method, path, timeout=3)
    host.decide("allow", "192.168.1.5", "x")
    assert not host.devices and not host.requests
    with pytest.raises(remote.RemoteError, match="keine Tailscale-Adresse"):
        remote.pair_device(tmp_path, "192.168.1.5")


def test_diagnosis_reaches_paired_pc_and_is_compared(tmp_path: Path, paired, monkeypatch) -> None:
    host, _, notes = paired
    speed = {"fps": 0.1}

    def build(_config, *, request, deep, **_rest) -> dict:
        assert deep
        return {
            "request": request,
            "deep": {"export": dict(speed), "components": {"gpu_tflops": speed["fps"]}},
            "findings": [
                {"status": "info", "title": "T", "detail": "D"},
                {"status": "<b>", "title": "x"},
            ],
        }

    monkeypatch.setattr("ruby_ai.support_report.build_report", build)
    ask = {"preset": "passthrough", "config": {"max_short_edge": 160}, "deep": True, "send": True}
    data = _run("diagnose", ask)[-1]["data"]
    assert data["sent_to"] == remote.load_peer(tmp_path / "client" / "remote")["name"]
    assert any("client" in note and len(note) == 1 for note in notes)

    # From here on, this process plays the PC that received the diagnosis.
    monkeypatch.setattr("ruby_ai.bridge._remote_dir", lambda: host.root)
    [entry] = _run("reports", {})[-1]["data"]
    opened = _run("reports", {"open": entry["name"]})[-1]["data"]
    assert opened["comparison"] is None
    assert opened["findings"] == [{"status": "info", "title": "T", "detail": "D"}]
    speed["fps"] = 0.4
    measured = _run("reports", {"open": entry["name"], "measure": True})[-1]["data"]
    assert measured["comparison"]["rows"][0]["factor"] == 4.0
    assert _run("reports", {"open": entry["name"]})[-1]["data"]["comparison"]
    assert _run("reports", {"open": "../host"})[-1]["type"] == "error"
    _run("reports", {"open": entry["name"], "delete": True})
    assert _run("reports", {})[-1]["data"] == []
    assert not list((host.root / "reports").iterdir())


def test_diagnosis_survives_lost_connection_and_host_limits_reports(
    tmp_path: Path, paired, monkeypatch
) -> None:
    host, peer, _ = paired
    monkeypatch.setattr("ruby_ai.support_report.build_report", lambda *_a, **_k: {"findings": []})
    remote.unpair(tmp_path / "client" / "remote")
    ask = {"preset": "passthrough", "send": True}
    data = _run("diagnose", ask)[-1]["data"]
    assert Path(data["path"]).is_file() and "kein anderer PC" in data["send_error"]

    client = remote.RemoteClient(peer)
    for wrong in ([], {"report": "x"}, {"client": "a" * remote._MAX_REPORT_BYTES, "report": {}}):
        with pytest.raises(remote.RemoteError):
            client.call("POST", "/reports", wrong)
    monkeypatch.setattr(remote, "_KEEP_REPORTS", 2)
    for _ in range(4):
        client.call("POST", "/reports", {"client": "x", "report": {}})
    assert len(remote.list_reports(host.root / "reports")) == 2
