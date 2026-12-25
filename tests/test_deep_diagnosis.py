"""Tests for the thorough diagnosis and the comparison of two PCs."""

import json
from pathlib import Path

from ruby_ai import deep_diagnosis
from ruby_ai.config import EnhanceConfig
from ruby_ai.deep_diagnosis import (
    compare_reports,
    deep_findings,
    measure_export,
    summarize_limits,
    summarize_windows,
)


def _report(fps: float, tflops: float, model_fps: float) -> dict:
    return {
        "model_test": {"fps": model_fps},
        "deep": {"export": {"fps": fps}, "components": {"gpu_tflops": tflops}},
    }


def test_comparison_separates_hardware_from_other_causes() -> None:
    own = _report(0.88, 72.0, 0.88)
    normal = compare_reports(_report(0.4, 34.0, 0.4), own)
    assert "passt zu den Grafikkarten" in normal["summary"]
    assert normal["rows"][0] == {
        "label": "Export (Bilder/s)", "theirs": 0.4, "own": 0.88, "factor": 2.2,
    }  # fmt: skip
    slow = compare_reports(_report(0.04, 34.0, 0.4), own)["summary"]
    assert "22,0-mal so schnell" in slow
    assert "nur das 2,1-Fache" in slow and "10,4-mal langsamer" in slow
    assert "erst der ganze Export bremst" in slow
    # A broken or manipulated report must not crash the app.
    assert compare_reports({"deep": "x", "model_test": {"fps": "1"}}, own)["rows"] == []


def test_each_cause_is_named() -> None:
    def titles(load: dict, **deep) -> list[str]:
        report = {"deep": {"export": {"load": load} | deep.pop("export", {}), **deep}}
        return [item["title"] for item in deep_findings(report)]

    assert titles({}) == []
    assert titles({"windows": {"paging_mb_s_avg": 40}}) == [
        "Windows lagert Arbeitsspeicher auf die Festplatte aus"
    ]
    assert titles({"limited_percent": {"hw_thermal": 80}}) == ["Grafikkarte wird zu heiß"]
    assert titles({"limited_percent": {"hw_power_brake": 80}}) == [
        "Grafikkarte bekommt zu wenig Strom"
    ]
    # Reaching the normal power limit is how a healthy card works.
    assert titles({"limited_percent": {"power_cap": 100}}) == []
    memory = [
        {"is_export": True, "dedicated_mb": 5000, "shared_mb": 4000},
        {"is_export": False, "dedicated_mb": 100, "shared_mb": 9000},
    ]
    assert titles({"programs": {"memory": memory}}) == ["Der Grafikspeicher läuft über"]
    top = [{"process": "python", "cores": 4}, {"process": "chrome", "cores": 3}]
    assert titles({"windows": {"cpu_top": top}}) == ["Andere Programme beschäftigen den Prozessor"]
    assert titles({}, hardware={"ram_modules_gb": [16]}) == ["Nur ein Speicherriegel eingebaut"]
    assert titles({}, components={"error": "x"}) == ["Einzeltest fehlgeschlagen"]


def test_samples_are_condensed() -> None:
    rows = [["0"] * 9 + [mask] for mask in ("0x4", "0x44", "0x0", "N/A")]
    limits = summarize_limits(rows)
    assert (limits["power_cap"], limits["hw_thermal"]) == (67, 33)
    assert summarize_windows([]) is None
    summary = summarize_windows(
        [
            {"pages_in": 0, "ram_free_mb": 900, "top": []},
            {"pages_in": 5120, "ram_free_mb": 200, "top": [{"process": "a", "cores": 1}]},
        ]
    )
    assert summary is not None
    assert (summary["paging_mb_s_avg"], summary["paging_mb_s_max"]) == (10.0, 20.0)
    assert summary["ram_free_mb_min"] == 200 and summary["cpu_percent_avg"] is None
    assert summary["cpu_top"][0]["process"] == "a"


def test_test_export_runs_for_real_and_stops_in_time(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(deep_diagnosis, "powershell_json", lambda _script: None)
    config = EnhanceConfig.from_preset("passthrough", max_short_edge=160, codec="libx264")
    result = measure_export(config, tmp_path, budget_sec=0.5)
    assert result["stopped_early"] and result["frames"] > 2 and result["fps"] > 0
    assert set(result["time_percent"]) == {"read", "ai", "save"}
    assert 50 <= sum(result["time_percent"].values()) <= 101
    json.dumps(result)
