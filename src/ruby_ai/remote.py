"""Let a paired PC run exports on this computer's graphics card.

One PC shares its power (`serve`), another one sends videos to it (`run_remote_job`). Both know
the same secret key from the pairing code. Every request and every answer is signed with it, so
strangers in the same network can neither start exports nor pretend to be the paired PC. The
transfer itself is not encrypted; between two homes, Tailscale takes care of that.

A paired PC can only upload videos, start exports with checked settings, fetch their results, and
leave a diagnosis of its own speed.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import http.client
import ipaddress
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from ruby_ai import __version__
from ruby_ai.ffmpeg import subprocess_creation_flags

PROTOCOL = 1
DEFAULT_PORT = int(os.environ.get("RUBY_AI_REMOTE_PORT") or 47815)
CHUNK_BYTES = 4 * 1024 * 1024
VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")

_CODE_PREFIX = "ruby-"
_FILE_MARK = "remote:/"
_CLOCK_TOLERANCE_SEC = 600
_POLL_SEC = 10.0
_LOST_CLIENT_SEC = 600.0
_LOST_HOST_SEC = 300.0
_KEEP_FILES_SEC = 24 * 3600
_ASK_SEC = 120.0
_MAX_REPORT_BYTES = 1024**2
_KEEP_REPORTS = 20
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}")
_INPUT_NAME = re.compile(r"[0-9a-f]{64}\.[a-z0-9]{3,4}")
_JOB_ID = re.compile(r"[0-9a-f]{24}")
_TAILSCALE = ipaddress.ip_network("100.64.0.0/10")

Notify = Callable[..., None]


class RemoteError(RuntimeError):
    """A problem that is explained to the user as it is."""


def keep_awake() -> None:
    """Keep Windows from falling asleep while the calling thread is alive."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x8000_0000 | 0x0000_0001)


@contextlib.contextmanager
def gpu_turn(lock_file: Path, on_wait: Callable[[], None]) -> Iterator[None]:
    """Run one export at a time, no matter which process or paired PC started it.

    The operating system releases the lock as soon as the process ends, even after a crash.
    """
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_file, "a+b") as handle:
        waiting = False
        while not _try_lock(handle.fileno()):
            if not waiting:
                on_wait()
                waiting = True
            time.sleep(0.5)
        yield


def _try_lock(descriptor: int) -> bool:
    try:
        if sys.platform == "win32":
            import msvcrt

            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


# --- Pairing -------------------------------------------------------------------------------------


def own_addresses() -> list[str]:
    """Addresses under which a paired PC can reach this one, best one first."""
    found: list[str] = []
    # Connecting a UDP socket sends nothing, it only reveals which address would be used.
    for target in ("100.100.100.100", "192.0.2.1"):
        with (
            contextlib.suppress(OSError),
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe,
        ):
            probe.connect((target, 9))
            found.append(probe.getsockname()[0])
    found = [ip for ip in dict.fromkeys(found) if _is_private(ip)]
    return sorted(found, key=lambda ip: ipaddress.ip_address(ip) not in _TAILSCALE)


def _is_private(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    mapped = getattr(ip, "ipv4_mapped", None)
    ip = mapped or ip
    return ip.is_private or ip.is_loopback or (ip.version == 4 and ip in _TAILSCALE)


def make_code(name: str, addresses: list[str], port: int, key: str) -> str:
    raw = json.dumps([PROTOCOL, name, addresses, port, key], separators=(",", ":"))
    return _CODE_PREFIX + base64.urlsafe_b64encode(raw.encode()).decode().rstrip("=")


def read_code(code: str) -> dict[str, Any]:
    text = "".join(code.split())
    try:
        if not text.startswith(_CODE_PREFIX):
            raise ValueError("prefix")
        body = text.removeprefix(_CODE_PREFIX)
        protocol, name, addresses, port, key = json.loads(
            base64.urlsafe_b64decode(body + "=" * (-len(body) % 4))
        )
        if len(bytes.fromhex(key)) < 16 or not addresses:
            raise ValueError("content")
        peer = {
            "name": str(name),
            "addresses": [str(item) for item in addresses],
            "port": int(port),
            "key": str(key),
        }
    except (ValueError, TypeError) as exc:
        raise RemoteError(
            "Der Kopplungscode ist ungültig. Bitte den ganzen Code kopieren, er beginnt mit "
            f"„{_CODE_PREFIX}“."
        ) from exc
    if protocol != PROTOCOL:
        raise RemoteError("Bitte ruby.ai auf beiden PCs auf den neuesten Stand bringen.")
    return peer


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    temporary.replace(path)


def load_peer(root: Path) -> dict[str, Any] | None:
    return _load_json(root / "peer.json")


def pair(root: Path, code: str) -> dict[str, Any]:
    peer = read_code(code)
    RemoteClient(peer).hello()
    _save_json(root / "peer.json", peer)
    return peer


def unpair(root: Path) -> None:
    (root / "peer.json").unlink(missing_ok=True)


# --- Diagnoses -----------------------------------------------------------------------------------


def send_report(peer: dict[str, Any] | None, text: str) -> str:
    """Hand a finished diagnosis to the paired PC and return its name."""
    if peer is None:
        raise RemoteError("Es ist kein anderer PC verbunden.")
    client = RemoteClient(peer, patience=20.0)
    client.call("POST", "/reports", {"client": socket.gethostname(), "report": json.loads(text)})
    return str(peer["name"])


def report_path(folder: Path, name: str) -> Path:
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{8}", name):
        raise ValueError("Invalid report name")
    return folder / f"{name}.json"


def read_report(path: Path) -> dict[str, Any]:
    data = _load_json(path)
    if data is None or not isinstance(data.get("report"), dict):
        raise RemoteError("Diese Diagnose gibt es nicht mehr.")
    return data


def checked_findings(report: dict[str, Any]) -> list[dict[str, str]]:
    """Take over only findings that the app can show."""
    found = report.get("findings")
    return [
        {key: str(item.get(key) or "") for key in ("status", "title", "detail")}
        for item in (found if isinstance(found, list) else [])
        if isinstance(item, dict) and item.get("status") in {"error", "warning", "info"}
    ]


def list_reports(folder: Path) -> list[dict[str, str]]:
    """Return the received diagnoses, newest first."""
    names = sorted((path.stem for path in folder.glob("*.json")), reverse=True)
    return [
        {
            "name": name,
            "client": str((_load_json(folder / f"{name}.json") or {}).get("client") or ""),
            "created": f"{name[6:8]}.{name[4:6]}.{name[:4]}, {name[9:11]}:{name[11:13]} Uhr",
        }
        for name in names
    ]


# --- Tailscale -----------------------------------------------------------------------------------


def _in_tailscale(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return ip.version == 4 and ip in _TAILSCALE


def tailscale_pcs() -> list[dict[str, Any]] | None:
    """Return the other Windows PCs in the Tailscale network, or None without Tailscale."""
    folder = Path(os.environ.get("PROGRAMFILES", "C:/Program Files")) / "Tailscale"
    program = shutil.which("tailscale") or str(folder / "tailscale.exe")
    try:
        answer = subprocess.run(
            [program, "status", "--json"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=True,
            creationflags=subprocess_creation_flags(),
        )
        status = json.loads(answer.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if status.get("BackendState") != "Running":
        return None
    found = []
    for peer in (status.get("Peer") or {}).values():
        address = next((ip for ip in peer.get("TailscaleIPs") or [] if _in_tailscale(ip)), None)
        if address and peer.get("OS") == "windows":
            name = str(peer.get("HostName") or address)
            found.append({"name": name, "ip": address, "online": bool(peer.get("Online"))})
    return sorted(found, key=lambda pc: (not pc["online"], pc["name"].lower()))


def _ask(address: str, method: str, path: str, *, timeout: float) -> dict[str, Any]:
    connection = http.client.HTTPConnection(address, DEFAULT_PORT, timeout=timeout)
    try:
        connection.request(method, path)
        response = connection.getresponse()
        answer = json.loads(response.read(65536))
    finally:
        connection.close()
    if response.status != 200 or not isinstance(answer, dict):
        raise OSError("unexpected answer")
    return answer


def discover() -> dict[str, Any]:
    """List the PCs in the Tailscale network and mark those that share their power."""
    pcs = tailscale_pcs()

    def check(pc: dict[str, Any]) -> dict[str, Any]:
        shares = False
        if pc["online"]:
            with contextlib.suppress(OSError, ValueError, http.client.HTTPException):
                shares = "ruby_ai" in _ask(pc["ip"], "GET", "/about", timeout=3)
        return pc | {"shares": shares}

    with ThreadPoolExecutor(16) as pool:
        return {"tailscale": pcs is not None, "pcs": list(pool.map(check, pcs or []))}


def pair_device(root: Path, address: str) -> dict[str, Any]:
    """Ask a PC in the Tailscale network for access and wait until its owner decides."""
    if not _in_tailscale(address):
        raise RemoteError("Das ist keine Tailscale-Adresse.")
    deadline = time.monotonic() + _ASK_SEC
    while True:
        try:
            answer = _ask(address, "POST", "/pair", timeout=10)
        except (OSError, ValueError, http.client.HTTPException) as exc:
            raise RemoteError(
                "Der andere PC antwortet nicht. Ist dort die Freigabe in ruby.ai eingeschaltet?"
            ) from exc
        if answer.get("state") == "allowed":
            break
        if answer.get("state") == "denied":
            raise RemoteError("Die Anfrage wurde auf dem anderen PC abgelehnt.")
        if time.monotonic() > deadline:
            raise RemoteError(
                "Auf dem anderen PC hat noch niemand zugestimmt. Bitte dort unter "
                "„Modelle & System“ auf „Erlauben“ klicken und dann noch einmal verbinden."
            )
        time.sleep(2)
    peer = {
        "name": str(answer["name"]),
        "addresses": [address],
        "port": DEFAULT_PORT,
        "key": str(answer["key"]),
        "device": str(answer["device"]),
    }
    RemoteClient(peer).hello()
    _save_json(root / "peer.json", peer)
    return peer


def firewall_blocks_us() -> bool:
    """Tell whether Windows was told to refuse connections to this program."""
    if sys.platform != "win32":
        return False
    import winreg

    program = os.path.realpath(getattr(sys, "_base_executable", sys.executable)).lower()
    path = r"SYSTEM\CurrentControlSet\Services\SharedAccess\Parameters\FirewallPolicy\FirewallRules"
    with contextlib.suppress(OSError), winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as rules:
        for index in range(winreg.QueryInfoKey(rules)[1]):
            rule = f"|{winreg.EnumValue(rules, index)[1]}|".lower()
            if (
                f"|app={program}|" in rule
                and "|action=block|" in rule
                and "|active=true|" in rule
                and "|dir=in|" in rule
                and "|protocol=17|" not in rule
            ):
                return True
    return False


# --- Signatures ----------------------------------------------------------------------------------


def _sign(key: str, *parts: str | bytes) -> str:
    text = b"\n".join(part.encode() if isinstance(part, str) else part for part in parts)
    return hmac.new(bytes.fromhex(key), text, hashlib.sha256).hexdigest()


def _digest(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


# --- Host ----------------------------------------------------------------------------------------


@dataclass
class _Job:
    id: str
    mode: str
    client: str
    client_job: str
    name: str
    payload: dict[str, Any]
    folder: Path
    state: str = "waiting"  # waiting, running, completed, failed, cancelled
    events: list[dict[str, Any]] = field(default_factory=list)
    progress: dict[str, Any] | None = None
    revision: int = 0
    seen: float = field(default_factory=time.monotonic)
    process: subprocess.Popen[str] | None = None

    @property
    def active(self) -> bool:
        return self.state in {"waiting", "running"}


class RemoteHost:
    """Everything a paired PC may do here: upload a video, export it, and fetch the result."""

    def __init__(self, root: Path, key: str, notify: Notify) -> None:
        self.root = root
        self.key = key
        self.notify = notify
        self.inputs = root / "inputs"
        self.work = root / "work"
        self.inputs.mkdir(parents=True, exist_ok=True)
        self.work.mkdir(parents=True, exist_ok=True)
        self.changed = threading.Condition()
        self.jobs: dict[str, _Job] = {}
        self._turn = threading.Lock()
        self._uploads = threading.Lock()
        self._nonces: dict[str, float] = {}
        saved = (_load_json(root / "host.json") or {}).get("devices")
        # Every allowed device has its own key, so that a single one can be locked out again.
        self.devices: dict[str, dict[str, str]] = saved if isinstance(saved, dict) else {}
        self.requests: dict[str, dict[str, Any]] = {}
        self.clean_up()

    # Access -----------------------------------------------------------------

    def key_of(self, device: str | None) -> str | None:
        """Return the secret of a paired device, or the one of the pairing code."""
        if device is None:
            return self.key
        entry = self.devices.get(device)
        return entry["key"] if entry else None

    def save(self) -> None:
        _save_json(self.root / "host.json", {"key": self.key, "devices": self.devices})

    def ask_for_access(self, address: str) -> dict[str, Any]:
        """Handle the wish of a Tailscale device to compute here. Tailscale vouches for it."""
        with self.changed:
            entry = self.devices.get(address)
            request = self.requests.get(address)
        if entry:
            name = socket.gethostname()
            return {"state": "allowed", "name": name, "device": address, "key": entry["key"]}
        now = time.monotonic()
        if request and request["denied"] and now - request["seen"] < 10:
            return {"state": "denied"}
        if request is None or request["denied"]:
            known = {pc["ip"]: pc["name"] for pc in tailscale_pcs() or []}
            request = {"name": known.get(address, address), "denied": False}
        with self.changed:
            self.requests[address] = request | {"seen": now}
        self.report_access()
        return {"state": "pending"}

    def report_access(self) -> None:
        now = time.monotonic()
        with self.changed:
            allowed = [{"ip": ip, "name": item["name"]} for ip, item in self.devices.items()]
            waiting = [
                {"ip": ip, "name": item["name"]}
                for ip, item in self.requests.items()
                if not item["denied"] and now - item["seen"] < 15
            ]
        self.notify(
            "host_access",
            allowed=allowed,
            requests=waiting,
            firewall_blocked=firewall_blocks_us(),
        )

    def decide(self, action: str, address: str, name: str) -> None:
        """Apply what the owner of this PC chose in the app."""
        if action in {"allow", "deny", "remove"} and not _in_tailscale(address):
            return
        with self.changed:
            if action == "allow" and address not in self.devices:
                self.devices[address] = {"name": name[:60], "key": secrets.token_hex(32)}
                self.requests.pop(address, None)
            elif action == "deny" and address in self.requests:
                self.requests[address] |= {"denied": True, "seen": time.monotonic()}
            elif action == "remove":
                self.devices.pop(address, None)
            self.save()
        self.report_access()

    def fresh(self, nonce: str, sent: float) -> bool:
        """Accept every signed request only once and only for a short time."""
        now = time.time()
        if abs(now - sent) > _CLOCK_TOLERANCE_SEC:
            return False
        with self.changed:
            limit = now - 2 * _CLOCK_TOLERANCE_SEC
            self._nonces = {n: t for n, t in self._nonces.items() if t > limit}
            if nonce in self._nonces:
                return False
            self._nonces[nonce] = now
        return True

    # Files ------------------------------------------------------------------

    def input_path(self, name: str) -> Path:
        if not _INPUT_NAME.fullmatch(name) or Path(name).suffix not in VIDEO_SUFFIXES:
            raise RemoteError("Dieses Videoformat wird nicht unterstützt.")
        return self.inputs / name

    def prepare_input(self, name: str, size: int) -> int:
        """Return how many bytes of this video are already here."""
        target = self.input_path(name)
        if target.is_file():
            return size
        part = target.with_name(target.name + ".part")
        have = part.stat().st_size if part.is_file() else 0
        if have > size:
            part.unlink()
            have = 0
        # The finished export and its parts need space as well.
        if shutil.disk_usage(self.inputs).free < size * 3 + 2 * 1024**3:
            raise RemoteError("Auf dem anderen PC ist zu wenig Speicherplatz frei.")
        return have

    def write_input(self, name: str, size: int, offset: int, body: bytes) -> int:
        target = self.input_path(name)
        with self._uploads:
            if target.is_file():
                return size
            part = target.with_name(target.name + ".part")
            have = part.stat().st_size if part.is_file() else 0
            # After a lost answer the same piece arrives twice; report the real position.
            if offset != have or have + len(body) > size:
                return have
            with part.open("ab") as handle:
                handle.write(body)
            have += len(body)
            if have < size:
                return have
            with part.open("rb") as handle:
                valid = hashlib.file_digest(handle, "sha256").hexdigest() == target.stem
                handle.seek(0)
                video = _looks_like_video(handle.read(16))
            if not valid or not video:
                part.unlink()
                raise RemoteError(
                    "Die Datei ist kein unterstütztes Video."
                    if valid
                    else "Das Video wurde fehlerhaft übertragen. Bitte noch einmal starten."
                )
            part.replace(target)
            return size

    def read_file(self, job: _Job, name: str, offset: int) -> bytes:
        path = job.folder / name
        if not _SAFE_NAME.fullmatch(name) or not path.is_file():
            raise RemoteError("Diese Datei gibt es nicht mehr.")
        with path.open("rb") as handle:
            handle.seek(max(0, offset))
            return handle.read(CHUNK_BYTES)

    def save_report(self, data: Any) -> None:
        """Keep the diagnosis of a paired PC until the owner of this PC has read it."""
        if not isinstance(data, dict) or not isinstance(data.get("report"), dict):
            raise RemoteError("Die Diagnose ist unvollständig angekommen.")
        folder = self.root / "reports"
        client = str(data.get("client") or "Anderer PC")[:60]
        name = f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(4)}"
        _save_json(report_path(folder, name), {"client": client, "report": data["report"]})
        for old in list_reports(folder)[_KEEP_REPORTS:]:
            path = report_path(folder, old["name"])
            path.unlink(missing_ok=True)
            path.with_suffix(".own").unlink(missing_ok=True)
        self.notify("host_report", client=client)

    def clean_up(self) -> None:
        """Delete videos and results of other people after a day."""
        limit = time.time() - _KEEP_FILES_SEC
        with self.changed:
            busy = {job.folder.name for job in self.jobs.values() if job.active}
            used = {
                Path(job.payload["input_path"]).name for job in self.jobs.values() if job.active
            }
        for path in self.inputs.iterdir():
            if path.name not in used and path.stat().st_mtime < limit:
                path.unlink(missing_ok=True)
        for path in self.work.iterdir():
            if path.name not in busy and path.stat().st_mtime < limit:
                shutil.rmtree(path, ignore_errors=True)
                with self.changed:
                    self.jobs.pop(path.name, None)
        resume = self.root / "resume"
        for path in resume.iterdir() if resume.is_dir() else ():
            if not busy and path.stat().st_mtime < limit:
                shutil.rmtree(path, ignore_errors=True)

    # Jobs -------------------------------------------------------------------

    def create_job(self, request: dict[str, Any]) -> _Job:
        mode = request.get("mode")
        if mode not in {"enhance", "preview"}:
            raise RemoteError("Diese Aufgabe wird auf dem anderen PC nicht unterstützt.")
        source = self.input_path(str(request.get("input")))
        if not source.is_file():
            raise RemoteError("Das Video ist noch nicht vollständig übertragen.")
        payload = checked_payload(request.get("payload"))
        # The same export always gets the same folder, so an interrupted one continues there.
        identity = json.dumps([mode, source.name, payload], sort_keys=True)
        job_id = hashlib.sha256(identity.encode()).hexdigest()[:24]
        folder = self.work / job_id
        with self.changed:
            known = self.jobs.get(job_id)
            if known is not None and (known.active or known.state == "completed"):
                known.client_job = str(request.get("client_job"))
                known.seen = time.monotonic()
                return known
            folder.mkdir(parents=True, exist_ok=True)
            os.utime(folder)
            payload |= {"job_id": job_id, "input_path": str(source)}
            if mode == "enhance":
                suffix = ".mov" if payload["config"].get("codec") == "prores_ks" else ".mp4"
                payload |= {
                    "output_path": str(folder / f"export{suffix}"),
                    # The other PC still has the original and creates the comparison itself.
                    "extract_preview_pair": False,
                }
            else:
                payload["output_dir"] = str(folder)
            job = _Job(
                id=job_id,
                mode=mode,
                client=str(request.get("client") or "Anderer PC")[:60],
                client_job=str(request.get("client_job")),
                name=str(request.get("name") or "Video")[:120],
                payload=payload,
                folder=folder,
            )
            self.jobs[job_id] = job
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    def _add(self, job: _Job, event: dict[str, Any]) -> None:
        with self.changed:
            if event["type"] == "progress":
                job.progress = event
            else:
                job.events.append(event)
                job.progress = None
            job.revision += 1
            self.changed.notify_all()

    def _finish(self, job: _Job, state: str, event: dict[str, Any] | None = None) -> None:
        with self.changed:
            if not job.active:
                return
            job.state = state
            if event is not None:
                job.events.append(event)
                job.progress = None
            job.revision += 1
            self.changed.notify_all()
        self._report(job)

    def _report(self, job: _Job) -> None:
        percent = (job.progress or {}).get("percent")
        self.notify(
            "host_job",
            id=job.id,
            client=job.client,
            name=job.name,
            state=job.state,
            percent=percent,
        )

    def _run(self, job: _Job) -> None:
        self._report(job)
        if self._turn.locked():
            message = "Wartet, bis der andere PC mit einem früheren Video fertig ist…"
            self._add(job, {"type": "status", "stage": "queue", "message": message})
        with self._turn:
            with self.changed:
                if job.state != "waiting":
                    return
                job.state = "running"
            try:
                self._run_worker(job)
            except Exception as exc:
                self._finish(job, "failed", {"type": "error", "message": str(exc)})
        self.clean_up()

    def _run_worker(self, job: _Job) -> None:
        log = job.folder / "worker.log"
        environment = os.environ | {
            "RUBY_AI_RESUME_DIR": str(self.root / "resume"),
            "PYTHONUTF8": "1",
        }
        with log.open("w", encoding="utf-8") as errors:
            process = subprocess.Popen(
                [sys.executable, "-m", "ruby_ai.bridge", job.mode],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=errors,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=environment,
                creationflags=subprocess_creation_flags(),
            )
        with self.changed:
            job.process = process
            cancelled = job.state == "cancelled"
        if cancelled:
            kill_tree(process)
        assert process.stdin is not None and process.stdout is not None
        with contextlib.suppress(OSError):
            process.stdin.write(json.dumps(job.payload))
            process.stdin.close()
        reported = 0.0
        for line in process.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            kind = event.get("type")
            event.pop("job_id", None)
            event = _hide_folder(event, job.folder)
            if kind == "completed":
                self._finish(job, "completed", event)
            elif kind == "error":
                self._finish(job, "failed", event)
            elif kind in {"status", "progress"}:
                self._add(job, event)
                if time.monotonic() - reported > 2:
                    reported = time.monotonic()
                    self._report(job)
        process.wait()
        if job.active:
            lines = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
            reason = lines[-1][:500] if lines else f"Code {process.returncode}"
            message = f"Der Export auf dem anderen PC wurde unerwartet beendet: {reason}"
            self._finish(job, "failed", {"type": "error", "message": message})

    def cancel(self, job: _Job) -> None:
        self._finish(job, "cancelled")
        process = job.process
        if process is not None and process.poll() is None:
            kill_tree(process)

    def remove(self, job: _Job) -> None:
        """Forget a job whose result was fetched, together with its files."""
        self.cancel(job)
        with self.changed:
            self.jobs.pop(job.id, None)
        if job.events and job.events[-1]["type"] == "completed":
            if job.process is not None:
                # Windows cannot delete the log while the worker is still closing.
                with contextlib.suppress(subprocess.TimeoutExpired):
                    job.process.wait(timeout=10)
            shutil.rmtree(job.folder, ignore_errors=True)

    def watch(self) -> None:
        """Stop exports nobody waits for any more; their progress stays saved for a while."""
        now = time.monotonic()
        with self.changed:
            lost = [j for j in self.jobs.values() if j.active and now - j.seen > _LOST_CLIENT_SEC]
        for job in lost:
            self.cancel(job)

    def stop(self) -> None:
        with self.changed:
            jobs = [job for job in self.jobs.values() if job.active]
        for job in jobs:
            self.cancel(job)

    def poll(self, job: _Job, since: int, revision: int) -> dict[str, Any]:
        deadline = time.monotonic() + _POLL_SEC
        with self.changed:
            job.seen = time.monotonic()
            while job.revision == revision and job.active:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self.changed.wait(remaining)
            return {
                "state": job.state,
                "revision": job.revision,
                "events": job.events[since:],
                "progress": job.progress,
            }


def _looks_like_video(head: bytes) -> bool:
    """Recognize real video containers; playlists could make FFmpeg open other files."""
    return (
        head[4:8] in {b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"}
        or head.startswith(b"\x1a\x45\xdf\xa3")
        or (head.startswith(b"RIFF") and head[8:11] == b"AVI")
    )


def checked_payload(raw: Any) -> dict[str, Any]:
    """Take over only harmless export settings: no paths, no foreign model files."""
    from ruby_ai.bridge import _build_enhance_config
    from ruby_ai.models import MODEL_REGISTRY

    raw = raw if isinstance(raw, dict) else {}
    config = dict(raw.get("config") or {})
    for name in ("allow_unsafe_pickle", "device", "compile_model", "async_io"):
        config.pop(name, None)
    payload: dict[str, Any] = {"preset": str(raw.get("preset")), "config": config}
    for name in ("start_sec", "duration_sec", "bitrate_kbps"):
        if raw.get(name) is not None:
            payload[name] = float(raw[name])
    _, checked = _build_enhance_config(payload)
    if checked.model not in MODEL_REGISTRY:
        raise RemoteError("Eigene KI-Modelle können nicht auf dem anderen PC benutzt werden.")
    return payload


def _hide_folder(value: Any, folder: Path) -> Any:
    """Replace paths inside the job folder by names the other PC can download."""
    if isinstance(value, str):
        path = Path(value)
        if path == folder:
            return _FILE_MARK
        if path.is_absolute() and path.parent == folder:
            return _FILE_MARK + path.name
        return value.replace(str(folder), "")
    if isinstance(value, dict):
        return {key: _hide_folder(item, folder) for key, item in value.items()}
    if isinstance(value, list):
        return [_hide_folder(item, folder) for item in value]
    return value


def kill_tree(process: subprocess.Popen[str]) -> None:
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True,
            check=False,
            creationflags=subprocess_creation_flags(),
        )
    else:
        process.terminate()


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows this option would allow a second program to take over the port.
    allow_reuse_address = sys.platform != "win32"

    def __init__(self, address: tuple[str, int], host: RemoteHost) -> None:
        self.host = host
        super().__init__(address, _Handler)

    def verify_request(self, request: Any, client_address: Any) -> bool:
        return _is_private(client_address[0])

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Lost connections are normal here; the other PC simply tries again."""


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60
    disable_nagle_algorithm = True
    server: _Server
    key: str = ""

    def log_message(self, *_args: Any) -> None:
        pass

    def do_GET(self) -> None:
        self._answer()

    do_POST = do_PUT = do_DELETE = do_GET

    def _open_request(self) -> dict[str, Any] | None:
        """Answer the only two questions a device may ask before it is paired."""
        # Both ends must be Tailscale addresses: only then is the sender proven and the key safe.
        sender, receiver = self.client_address[0], self.connection.getsockname()[0]
        if not (_in_tailscale(sender) and _in_tailscale(receiver)):
            return None
        if (self.command, self.path) == ("GET", "/about"):
            return {"ruby_ai": __version__}
        if (self.command, self.path) == ("POST", "/pair"):
            return self.server.host.ask_for_access(sender)
        return None

    def _answer(self) -> None:
        host = self.server.host
        if "X-Ruby-Sign" not in self.headers:
            self.close_connection = True
            opened = self._open_request()
            status = 401 if opened is None else 200
            return self._send(status, json.dumps(opened or {}).encode(), nonce="")
        key = host.key_of(self.headers.get("X-Ruby-Device"))
        if key is None:
            self.close_connection = True
            return self._send(401, b"{}", nonce="")
        self.key = key
        nonce = self.headers.get("X-Ruby-Nonce", "")
        try:
            sent = float(self.headers.get("X-Ruby-Time", ""))
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            sent, length = 0.0, -1
        if not re.fullmatch(r"[0-9a-f]{32}", nonce) or not 0 <= length <= CHUNK_BYTES + 65536:
            self.close_connection = True
            return self._send(400, b"{}", nonce="")
        body = self.rfile.read(length)
        expected = _sign(
            key, self.command, self.path, self.headers["X-Ruby-Time"], nonce, _digest(body)
        )
        if not hmac.compare_digest(expected, self.headers.get("X-Ruby-Sign", "")):
            return self._send(401, b"{}", nonce="")
        if not host.fresh(nonce, sent):
            return self._send(409, json.dumps({"now": time.time()}).encode(), nonce=nonce)
        try:
            status, answer = 200, self._route(host, body)
        except RemoteError as exc:
            status, answer = 422, {"message": str(exc)}
        except Exception as exc:
            status, answer = 422, {"message": f"{type(exc).__name__}: {exc}"}
        raw = answer if isinstance(answer, bytes) else json.dumps(answer).encode()
        self._send(status, raw, nonce=nonce)

    def _send(self, status: int, body: bytes, *, nonce: str) -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        if nonce:
            signature = _sign(self.key, "answer", nonce, str(status), _digest(body))
            self.send_header("X-Ruby-Sign", signature)
        self.end_headers()
        self.wfile.write(body)

    def _route(self, host: RemoteHost, body: bytes) -> Any:
        url = urlsplit(self.path)
        query = {key: values[0] for key, values in parse_qs(url.query).items()}
        match [self.command, *url.path.strip("/").split("/")]:
            case ["GET", "hello"]:
                return {
                    "protocol": PROTOCOL,
                    "version": __version__,
                    "name": socket.gethostname(),
                    "busy": any(job.active for job in list(host.jobs.values())),
                }
            case ["POST", "inputs", name]:
                return {"offset": host.prepare_input(name, int(query["size"]))}
            case ["PUT", "inputs", name]:
                size, offset = int(query["size"]), int(query["offset"])
                return {"offset": host.write_input(name, size, offset, body)}
            case ["POST", "reports"]:
                if len(body) > _MAX_REPORT_BYTES:
                    raise RemoteError("Die Diagnose ist zu groß.")
                host.save_report(json.loads(body))
                return {}
            case ["POST", "jobs"]:
                return {"id": host.create_job(json.loads(body)).id}
            case ["DELETE", "client-jobs", client_job]:
                for job in list(host.jobs.values()):
                    if job.client_job == client_job:
                        host.cancel(job)
                return {}
            case [method, "jobs", job_id, *rest] if _JOB_ID.fullmatch(job_id):
                job = host.jobs.get(job_id)
                if job is None:
                    raise RemoteError(
                        "Der andere PC kennt diesen Export nicht mehr. Bitte noch einmal starten."
                    )
                job.seen = time.monotonic()
                match [method, *rest]:
                    case ["GET"]:
                        return host.poll(job, int(query["since"]), int(query["revision"]))
                    case ["DELETE"]:
                        host.remove(job)
                        return {}
                    case ["GET", "files", name]:
                        return host.read_file(job, name, int(query["offset"]))
        raise RemoteError("Unbekannte Anfrage. Bitte ruby.ai auf beiden PCs aktualisieren.")


def start_host(
    root: Path, notify: Notify, *, port: int = DEFAULT_PORT, new_code: bool = False
) -> tuple[_Server, dict[str, Any]]:
    """Open the door for the paired PC and return the server with its pairing code."""
    settings = _load_json(root / "host.json") or {}
    key = settings.get("key")
    if new_code or not isinstance(key, str) or len(key) != 64:
        key = secrets.token_hex(32)
        _save_json(root / "host.json", settings | {"key": key})
    try:
        server = _Server(("0.0.0.0", port), RemoteHost(root, key, notify))
    except OSError as exc:
        raise RemoteError(
            "Die Freigabe konnte nicht starten. Läuft ruby.ai auf diesem PC vielleicht zweimal? "
            f"({exc})"
        ) from exc
    addresses = own_addresses()
    name = socket.gethostname()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, {
        "name": name,
        "code": make_code(name, [*addresses, name], server.server_port, key),
        "tailscale": any(ipaddress.ip_address(ip) in _TAILSCALE for ip in addresses),
    }


def serve(root: Path, notify: Notify, *, new_code: bool = False) -> None:
    """Share this PC until the app closes our standard input."""
    server, info = start_host(root, notify, new_code=new_code)
    keep_awake()
    notify("host_ready", **info)
    closed = threading.Event()

    def wait_for_app() -> None:
        while line := sys.stdin.readline():
            with contextlib.suppress(ValueError, AttributeError):
                order = json.loads(line)
                server.host.decide(
                    str(order.get("action")), str(order.get("ip") or ""), str(order.get("name"))
                )
        closed.set()

    threading.Thread(target=wait_for_app, daemon=True).start()
    try:
        while not closed.wait(10):
            server.host.watch()
            if server.host.requests:
                server.host.report_access()  # Requests disappear when nobody waits any more.
    finally:
        server.host.stop()
        server.shutdown()


# --- Client --------------------------------------------------------------------------------------


class RemoteClient:
    """Signed requests to the paired PC that survive short connection losses."""

    def __init__(self, peer: dict[str, Any], *, patience: float = _LOST_HOST_SEC) -> None:
        self.peer = peer
        self.patience = patience
        self._connection: http.client.HTTPConnection | None = None
        self._skew = 0.0

    def _connect(self) -> http.client.HTTPConnection:
        if self._connection is not None:
            return self._connection
        error: OSError = OSError("no address")
        for address in self.peer["addresses"]:
            connection = http.client.HTTPConnection(address, self.peer["port"], timeout=5)
            try:
                connection.connect()
            except OSError as exc:
                error = exc
                continue
            connection.sock.settimeout(60)
            connection.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._connection = connection
            return connection
        raise error

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def _once(self, method: str, path: str, body: bytes) -> tuple[int, bytes]:
        connection = self._connect()
        nonce, sent = secrets.token_hex(16), f"{time.time() + self._skew:.3f}"
        headers = {
            "X-Ruby-Time": sent,
            "X-Ruby-Nonce": nonce,
            "X-Ruby-Sign": _sign(self.peer["key"], method, path, sent, nonce, _digest(body)),
        }
        if device := self.peer.get("device"):
            headers["X-Ruby-Device"] = device
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        answer = response.read()
        if response.status == 401:
            raise RemoteError(
                f"„{self.peer['name']}“ lehnt die Verbindung ab. Wahrscheinlich wurde dort die "
                "Erlaubnis entfernt oder ein neuer Code erstellt. Bitte neu verbinden."
            )
        expected = _sign(self.peer["key"], "answer", nonce, str(response.status), _digest(answer))
        if not hmac.compare_digest(expected, response.headers.get("X-Ruby-Sign", "")):
            raise OSError("unsigned answer")
        return response.status, answer

    def request(self, method: str, path: str, body: bytes = b"") -> bytes:
        deadline = time.monotonic() + self.patience
        delay = 1.0
        while True:
            try:
                status, answer = self._once(method, path, body)
                if status == 409:  # The clocks of both PCs differ.
                    self._skew = float(json.loads(answer)["now"]) - time.time()
                    status, answer = self._once(method, path, body)
            except (OSError, http.client.HTTPException) as exc:
                self.close()
                if time.monotonic() + delay > deadline:
                    raise RemoteError(
                        f"„{self.peer['name']}“ ist nicht erreichbar. Bitte prüfen: Ist der PC an, "
                        "läuft dort ruby.ai mit eingeschalteter Freigabe, und sind beide PCs im "
                        "selben Netz oder mit Tailscale verbunden?"
                    ) from exc
                time.sleep(delay)
                delay = min(delay * 2, 15.0)
                continue
            if status != 200:
                message = json.loads(answer or b"{}").get("message")
                raise RemoteError(str(message or f"Fehler {status} auf dem anderen PC."))
            return answer

    def call(self, method: str, path: str, data: Any = None) -> dict[str, Any]:
        body = b"" if data is None else json.dumps(data).encode()
        return json.loads(self.request(method, path, body))

    def hello(self) -> dict[str, Any]:
        patience, self.patience = self.patience, 0.0
        try:
            answer = self.call("GET", "/hello")
        finally:
            self.patience = patience
        if answer.get("protocol") != PROTOCOL:
            raise RemoteError("Bitte ruby.ai auf beiden PCs auf den neuesten Stand bringen.")
        return answer

    def upload(self, source: Path, on_percent: Callable[[int], None]) -> str:
        with source.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
            size = handle.tell()
            name = f"{digest}{source.suffix.lower()}"
            path = f"/inputs/{name}?size={size}"
            offset = int(self.call("POST", path)["offset"])
            while offset < size:
                on_percent(int(offset * 100 / size))
                handle.seek(offset)
                answer = self.request("PUT", f"{path}&offset={offset}", handle.read(CHUNK_BYTES))
                offset = int(json.loads(answer)["offset"])
        return name

    def download(self, job_id: str, name: str, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(f"{target.name}.{uuid.uuid4().hex[:8]}.part")
        try:
            with part.open("wb") as handle:
                while True:
                    path = f"/jobs/{job_id}/files/{name}?offset={handle.tell()}"
                    piece = self.request("GET", path)
                    handle.write(piece)
                    if len(piece) < CHUNK_BYTES:
                        break
            part.replace(target)
        finally:
            part.unlink(missing_ok=True)


def run_remote_job(
    peer: dict[str, Any],
    mode: str,
    payload: dict[str, Any],
    emit: Callable[[dict[str, Any]], None],
    place: Callable[[str], Path],
) -> dict[str, Any]:
    """Export on the paired PC and return its result with local paths.

    `place` decides where a downloaded file goes.
    """
    keep_awake()
    client = RemoteClient(peer)
    source = Path(str(payload["input_path"])).expanduser()

    def status(stage: str, message: str) -> None:
        emit({"type": "status", "stage": stage, "message": message})

    status("connect", f"Verbinde mit „{peer['name']}“…")
    client.hello()
    if payload.get("reference_path"):
        raise RemoteError(
            "Ein Referenz-Clip geht nur auf diesem PC. Bitte entfernen oder hier rechnen."
        )
    upload = f"Übertrage das Video an „{peer['name']}“…"
    name = client.upload(source, lambda percent: status("upload", f"{upload} {percent} %"))
    status("remote", f"„{peer['name']}“ bereitet den Export vor…")
    job_id = client.call(
        "POST",
        "/jobs",
        {
            "mode": mode,
            "input": name,
            "name": source.name,
            "client": socket.gethostname(),
            "client_job": str(payload.get("job_id")),
            "payload": {
                key: payload.get(key)
                for key in ("preset", "config", "start_sec", "duration_sec", "bitrate_kbps")
            },
        },
    )["id"]

    since, revision = 0, -1
    result: dict[str, Any] | None = None
    while result is None:
        answer = client.call("GET", f"/jobs/{job_id}?since={since}&revision={revision}")
        revision = answer["revision"]
        since += len(answer["events"])
        for event in answer["events"]:
            if event["type"] == "error":
                raise RemoteError(str(event["message"]))
            if event["type"] == "completed":
                result = event["result"]
            else:
                emit(event)
        if result is None and answer["progress"]:
            emit(answer["progress"])
        if result is None and answer["state"] not in {"waiting", "running"}:
            raise RemoteError(f"Der Export wurde auf „{peer['name']}“ beendet.")

    status("download", f"Hole das fertige Video von „{peer['name']}“…")
    fetched: dict[str, str] = {}

    def localize(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: localize(item) for key, item in value.items()}
        if not isinstance(value, str) or not value.startswith(_FILE_MARK):
            return value
        file = value.removeprefix(_FILE_MARK)
        if not file:
            return str(place(""))
        if not _SAFE_NAME.fullmatch(file):
            raise RemoteError("Der andere PC hat einen ungültigen Dateinamen geschickt.")
        if file not in fetched:
            target = place(file)
            client.download(job_id, file, target)
            fetched[file] = str(target)
        return fetched[file]

    local = localize(result)
    # Everything arrived, so a lost connection must not turn this into a failure.
    with contextlib.suppress(RemoteError):
        client.patience = 5.0
        client.call("DELETE", f"/jobs/{job_id}")
    client.close()
    return local


def cancel_remote_job(peer: dict[str, Any], client_job: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9-]{1,64}", client_job):
        raise ValueError("Invalid job id")
    RemoteClient(peer, patience=20.0).call("DELETE", f"/client-jobs/{client_job}")
