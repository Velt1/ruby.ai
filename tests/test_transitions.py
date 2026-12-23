"""Tests for AI transitions against a local stand-in for the fal.ai API."""

import io
import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from ruby_ai import cloud_video, transitions
from ruby_ai.bridge import BridgeEmitter, run_bridge_command
from ruby_ai.cloud_video import CLOUD_MODELS, CloudError, SpendingLedger
from ruby_ai.ffmpeg import probe_video, require_binary


def _clip(path: Path, size: str, color: str, *, audio: bool, seconds: float = 1.0) -> Path:
    cmd = [require_binary("ffmpeg"), "-y", "-v", "error"]
    cmd += ["-f", "lavfi", "-i", f"color={color}:size={size}:rate=24:duration={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=duration={seconds}", "-c:a", "aac"]
    subprocess.run([*cmd, "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


class FakeFal:
    def __init__(self, video: bytes) -> None:
        self.video = video
        self.submitted: list[tuple[str, dict]] = []
        self.uploads: list[bytes] = []
        self.calls: list[tuple[str, str]] = []
        self.result_error: tuple[int, dict] | None = None
        self.submit_error: tuple[int, dict] | None = None
        self.status_codes = [500, 200]  # First status poll fails temporarily.
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def _reply(self, code: int, body: dict | bytes) -> None:
                raw = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _handle(self) -> None:
                data = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                fake.calls.append((self.command, self.path))
                base = fake.url
                if self.path.startswith("/bucket/"):
                    assert self.headers.get("Authorization") is None
                    fake.uploads.append(data)
                    return self._reply(200, b"")
                if self.path == "/result.mp4":
                    assert self.headers.get("Authorization") is None
                    return self._reply(200, fake.video)
                assert self.headers["Authorization"] == "Key id:secret"
                if self.path.startswith("/storage/upload/initiate"):
                    n = len(fake.calls)
                    urls = {"upload_url": f"{base}/bucket/{n}", "file_url": f"https://cdn/{n}.jpg"}
                    return self._reply(200, urls)
                if self.path.endswith("/status"):
                    code = fake.status_codes.pop(0) if len(fake.status_codes) > 1 else 200
                    return self._reply(code, {"status": "COMPLETED"} if code == 200 else {})
                if self.path == "/req/1":
                    if fake.result_error:
                        return self._reply(*fake.result_error)
                    return self._reply(200, {"video": {"url": f"{base}/result.mp4"}})
                if fake.submit_error:
                    return self._reply(*fake.submit_error)
                fake.submitted.append((self.path, json.loads(data)))
                self._reply(
                    200,
                    {
                        "status_url": f"{base}/req/1/status",
                        "response_url": f"{base}/req/1",
                        "cancel_url": f"{base}/req/1/cancel",
                    },
                )

            do_GET = do_POST = do_PUT = _handle

            def log_message(self, *_args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def fal(tmp_path, monkeypatch):
    video = _clip(tmp_path / "generated.mp4", "360x640", "green", audio=False)
    fake = FakeFal(video.read_bytes())
    monkeypatch.setattr(cloud_video, "QUEUE_URL", fake.url)
    monkeypatch.setattr(cloud_video, "REST_URL", fake.url)
    monkeypatch.setattr(cloud_video, "POLL_INTERVAL_SEC", 0.01)
    monkeypatch.setenv("RUBY_AI_CACHE_DIR", str(tmp_path / "cache" / "models"))
    yield fake
    fake.server.shutdown()


def _payload(tmp_path: Path, **overrides) -> dict:
    return {
        "job_id": "t1",
        "clip_a": str(_clip(tmp_path / "a.mp4", "360x640", "red", audio=True)),
        "clip_b": str(_clip(tmp_path / "b.mp4", "640x360", "blue", audio=False)),
        "model": "pixverse-v6",
        "style": "whip-pan",
        "duration": 5,
        "cut_a": 0.5,
        "cut_b": 0.25,
        "upscale": False,
        "monthly_limit_usd": 1.0,
        **overrides,
    }


def _run(payload: dict, monkeypatch) -> list[dict]:
    monkeypatch.setenv("FAL_KEY", "id:secret")
    buf = io.StringIO()
    run_bridge_command("transition", payload, emitter=BridgeEmitter(buf))
    assert "secret" not in buf.getvalue()
    return [json.loads(line) for line in buf.getvalue().splitlines()]


def _pixel(video: Path, at: float, x: str = "iw/2") -> tuple[int, int, int]:
    cmd = [require_binary("ffmpeg"), "-v", "error", "-ss", str(at), "-i", str(video)]
    cmd += ["-vf", f"crop=2:2:{x}:ih/2", "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo"]
    raw = subprocess.run([*cmd, "-"], check=True, capture_output=True).stdout
    return raw[0], raw[1], raw[2]


def test_transition_end_to_end(fal, tmp_path, monkeypatch) -> None:
    events = _run(_payload(tmp_path), monkeypatch)
    assert events[-1]["type"] == "completed", events[-1]
    result = events[-1]["result"]
    assert any(e["type"] == "cloud_request" and e["cancel_url"] for e in events)

    path, request = fal.submitted[0]
    assert path == "/fal-ai/pixverse/v6/transition" and len(fal.submitted) == 1
    assert request["aspect_ratio"] == "9:16" and request["duration"] == 5
    assert request["first_image_url"] != request["end_image_url"]
    assert len(fal.uploads) == 2 and all(u.startswith(b"\xff\xd8") for u in fal.uploads)

    out = Path(result["output_path"])
    info = probe_video(out)
    assert (info.display_width, info.display_height) == (720, 1280)
    assert info.has_audio and info.duration == pytest.approx(0.5 + 1.0 + 0.75, abs=0.12)
    # Order is A, transition, B; landscape clip B fills the portrait frame without black bars.
    red, green, blue = _pixel(out, 0.2), _pixel(out, 1.0), _pixel(out, 1.9, x="0")
    assert red[0] > 150 and green[1] > 80 and blue[2] > 150
    assert Path(result["transition_path"]).is_file()
    assert result["cost_usd"] == result["month_usd"] == pytest.approx(0.225)


def test_monthly_limit_blocks_before_any_request(fal, tmp_path, monkeypatch) -> None:
    events = _run(_payload(tmp_path, monthly_limit_usd=0.1), monkeypatch)
    assert "Monatslimit" in events[-1]["message"]
    assert fal.calls == []


@pytest.mark.parametrize("where", ["submit_error", "result_error"])
def test_failed_generation_is_not_counted(fal, tmp_path, monkeypatch, where) -> None:
    setattr(fal, where, (422, {"detail": [{"type": "content_policy_violation"}]}))
    events = _run(_payload(tmp_path), monkeypatch)
    assert "Inhaltsregeln" in events[-1]["message"]
    assert cloud_video.SpendingLedger(tmp_path / "cache" / "cloud-usage.json").month_total() == 0


def test_paid_result_survives_assembly_failure(fal, tmp_path, monkeypatch) -> None:
    def broken(*_args, **_kwargs) -> None:
        raise RuntimeError("kaputt")

    monkeypatch.setattr(transitions, "assemble", broken)
    events = _run(_payload(tmp_path), monkeypatch)
    assert "gespeichert" in events[-1]["message"]
    assert len(list(tmp_path.glob("*_nur_Uebergang.mp4"))) == 1


def test_key_is_never_sent_to_foreign_hosts() -> None:
    with pytest.raises(CloudError):
        cloud_video.FalClient("id:secret")._json("GET", "https://queue.fal.run.evil.test/x")


def test_missing_key_and_bad_input_cost_nothing(fal, tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("FAL_KEY", raising=False)
    buf = io.StringIO()
    run_bridge_command("transition", _payload(tmp_path), emitter=BridgeEmitter(buf))
    assert "Schlüssel" in buf.getvalue()
    assert "zu kurz" in _run(_payload(tmp_path, cut_b=5.0), monkeypatch)[-1]["message"]
    assert fal.calls == []


@pytest.mark.parametrize("model", CLOUD_MODELS.values(), ids=lambda m: m.key)
def test_every_model_builds_a_valid_request(model) -> None:
    for duration in model.durations:
        request = model.build_request("x", "https://a", "https://b", duration, 1080, 1920)
        assert request[model.start_field] == "https://a"
        assert request[model.end_field] == "https://b"
        assert request.get("aspect_ratio") in (None, "auto", "adaptive", "9:16")
        assert 0 < model.cost_usd(duration) < 2


def test_ledger_ignores_broken_file(tmp_path) -> None:
    path = tmp_path / "usage.json"
    path.write_text("{oops", encoding="utf-8")
    ledger = SpendingLedger(path)
    ledger.add("1", "m", 0.5)
    assert ledger.month_total() == 0.5
