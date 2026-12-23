"""Tests for the shareable performance report."""

import io
import json

from ruby_ai import support_report
from ruby_ai.bridge import BridgeEmitter, run_bridge_command
from ruby_ai.support_report import derive_findings, redact, summarize_smi


def test_redact_removes_paths_names_and_file_names() -> None:
    dirty = {
        "error": "Cannot read 'C:\\Users\\Max Muster\\Urlaub 1.mp4': broken",
        "list": ["Urlaub 1.mp4 fehlt", "PC von muster", "/home/muster/clip.mov", 3],
        "gpu": "NVIDIA GeForce RTX 3060",
        "unc": "\\\\nas\\filme\\a.mp4",
    }
    clean = redact(dirty, ["Urlaub 1.mp4", "Muster"])
    text = json.dumps(clean).lower()
    for secret in ("muster", "urlaub", "users", "nas", "clip.mov"):
        assert secret not in text
    assert clean["gpu"] == dirty["gpu"]
    assert clean["error"].endswith("': broken")
    assert clean["list"][-1] == 3


def test_summarize_smi_handles_laptop_gaps_and_throttling() -> None:
    raw = (
        "10, 2000, 6144, 300, 2100, 15.5, [N/A], 60, P8, 0x0000000000000001\n"
        "90, 2500, 6144, 900, 2100, 40.0, [N/A], 88, P3, 0x0000000000000020\n"
        "cut off"
    )
    summary = summarize_smi(raw)
    assert summary is not None
    assert summary["gpu_percent_avg"] == 50.0
    assert summary["power_w_limit"] is None
    assert summary["clock_mhz_max"] == 900
    assert summary["throttled"] is True
    assert summarize_smi("") is None
    # The ordinary power cap is normal under load and must not alarm anyone.
    assert not summarize_smi(raw.replace("20\n", "04\n"))["throttled"]


def test_findings_name_each_cause() -> None:
    def titles(**report) -> list[str]:
        return [item["title"] for item in derive_findings(report)]

    load = {"gpu_percent_max": 99, "clock_mhz_max": 600, "clock_mhz_limit": 2100}
    assert titles() == []
    assert titles(model_test={"backend": "cpu"}) == ["Die KI rechnet auf dem Prozessor"]
    assert titles(system={"on_battery": True}) == ["Laptop läuft im Akkubetrieb"]
    assert "Grafikkarte taktet zu niedrig" in titles(model_test={"load": {"nvidia": load}})
    assert "Zu wenig freier Grafikspeicher" in titles(model_test={"vram_free_gb_before": 1.0})
    assert "Video lesen und speichern bremst" in titles(
        model_test={"fps": 5.0}, ffmpeg_test={"fps": 1.0}
    )
    assert "Auslastung während des Exports" in titles(
        live_load={"nvidia": {"gpu_percent_avg": 5.0}}
    )
    memory = [
        {"process": "python", "dedicated_mb": 40},
        {"process": "python", "dedicated_mb": 900, "is_diagnosis": True},
        {"process": "game", "dedicated_mb": 4000},
    ]
    assert "Export nutzt den Grafikspeicher kaum" in titles(
        live_load={"windows": {"memory": memory}}
    )
    early = derive_findings(
        {"model_test": {"fps": 0.5}, "jobs": [{"mode": "enhance", "fps": 0.04, "frames_done": 1}]}
    )
    assert "steigt am Anfang" in early[-1]["detail"]


def test_bridge_diagnose_survives_failing_tests_and_saves_file(tmp_path, monkeypatch) -> None:
    def broken(_config):
        raise RuntimeError("CUDA error in C:\\secret\\file.py")

    monkeypatch.setenv("RUBY_AI_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(support_report, "_benchmark_model", broken)
    monkeypatch.setattr(support_report, "_benchmark_ffmpeg", lambda _config: {"fps": 30.0})
    buf = io.StringIO()
    assert run_bridge_command("diagnose", {"preset": "fast"}, emitter=BridgeEmitter(buf)) == 0
    data = json.loads(buf.getvalue())["data"]
    saved = json.loads(next((tmp_path / "diagnostics").glob("*.json")).read_text("utf-8"))
    assert saved == json.loads(data["text"])
    assert "CUDA error" in saved["model_test"]["error"]
    assert "secret" not in data["text"]
    assert any(f["title"] == "KI-Test fehlgeschlagen" for f in data["findings"])
