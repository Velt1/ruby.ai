"""Tests for the performance mode."""

import io
import json
import os
import subprocess
import sys

import pytest

from ruby_ai import bridge, ffmpeg, performance
from ruby_ai.performance import Freed, Process

GIB = 1024**3
PROCESSES = [
    Process(1, 0, "explorer.exe"),
    Process(10, 1, "ruby-ai-desktop.exe"),
    Process(11, 10, "msedgewebview2.exe"),
    Process(12, 10, "python.exe"),
    Process(13, 12, "python.exe"),
    Process(14, 13, "ffmpeg.exe"),
    Process(20, 1, "chrome.exe"),
    Process(21, 20, "chrome.exe"),
    Process(30, 1, "msedgewebview2.exe"),
    Process(40, 1, "Discord.exe"),
    Process(50, 1, "obs64.exe"),
]


def test_only_big_foreign_programs_are_chosen() -> None:
    own = performance.own_processes(PROCESSES, 13)
    assert own == {10, 11, 12, 13, 14}
    memory = {process.pid: GIB for process in PROCESSES}
    memory |= {20: GIB // 4, 21: 2 * GIB, 40: GIB // 10}
    chosen = performance.choose_programs(PROCESSES, memory, own)
    assert chosen == {"chrome.exe": [20, 21], "msedgewebview2.exe": [30]}
    assert list(chosen) == ["chrome.exe", "msedgewebview2.exe"]


def test_reused_process_ids_do_not_loop() -> None:
    loop = [Process(1, 2, "python.exe"), Process(2, 1, "python.exe")]
    assert performance.own_processes(loop, 1) == {1, 2}


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_memory_of_a_program_moves_away_and_comes_back_intact(monkeypatch) -> None:
    code = (
        "import os,sys;b=os.urandom(1<<20)*600;print(os.getpid(),flush=True);"
        "sys.stdin.readline();print(b==b[:1<<20]*600)"
    )
    program = subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert program.stdout is not None
    pid = int(program.stdout.readline())
    # Pretend that only this program is running, so that the test leaves the real ones alone.
    monkeypatch.setattr(performance, "_list_processes", lambda: [Process(pid, 0, "Browser.exe")])
    assert performance.free_memory(enough=0) is None
    freed = performance.free_memory(enough=1 << 60)
    assert freed is not None and freed.programs == ["browser"]
    assert (performance._memory_of(pid) or 0) < 100 * 1024**2
    assert program.communicate("\n")[0].strip() == "True"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_priority_ends_with_the_export() -> None:
    kernel32 = performance._kernel32
    process = kernel32.GetCurrentProcess()
    before = kernel32.GetPriorityClass(process), ffmpeg.subprocess_creation_flags()
    with pytest.raises(ValueError), performance.priority():
        assert kernel32.GetPriorityClass(process) == 0x8000
        child = [sys.executable, "-c", "import time; time.sleep(5)"]
        started = subprocess.Popen(child, creationflags=ffmpeg.subprocess_creation_flags())
        assert kernel32.GetPriorityClass(int(started._handle)) == 0x8000
        started.kill()
        raise ValueError
    assert (kernel32.GetPriorityClass(process), ffmpeg.subprocess_creation_flags()) == before


def test_export_reports_what_was_freed(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("RUBY_AI_CACHE_DIR", str(tmp_path / "models"))
    calls = []
    monkeypatch.setattr(
        performance, "free_memory", lambda: calls.append(os.getpid()) or Freed(5.25, ["chrome"])
    )
    out = io.StringIO()
    emitter = bridge.BridgeEmitter(out)
    with bridge._export_turn(emitter, "a", performance=False):
        assert not calls and not out.getvalue()
    with bridge._export_turn(emitter, "a", performance=True):
        assert calls
    last = json.loads(out.getvalue().splitlines()[-1])
    assert last["message"] == "5,2 GB Arbeitsspeicher freigeräumt"
    assert last["detail"] == "Ausgelagert: chrome"
