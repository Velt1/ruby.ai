"""fal.ai client for AI transitions: model catalogue, queue requests, and local spending limit."""

from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

QUEUE_URL = "https://queue.fal.run"
REST_URL = "https://rest.fal.ai"
PRICES_CHECKED_ON = "2026-12-23"
POLL_INTERVAL_SEC = 3.0
MAX_WAIT_SEC = 30 * 60
_USER_AGENT = "ruby-ai-studio"
# Uploaded frames and generated clips are removed from fal's servers after one day.
_LIFECYCLE = json.dumps({"expiration_duration_seconds": 86400})


class CloudError(RuntimeError):
    """A cloud problem already phrased for the user."""


class ModelFailedError(CloudError):
    """The model finished without a result; fal.ai only bills successful outputs."""


@dataclass(frozen=True, slots=True)
class CloudModel:
    """A fal.ai model that generates a clip between a first and a last frame."""

    key: str
    label: str
    note: str
    endpoint: str
    start_field: str
    end_field: str
    durations: tuple[int, ...]
    usd_per_sec: float
    duration_format: str = "int"  # int | str | seconds ("5s")
    # Models without automatic aspect ratio need the closest of these passed explicitly.
    aspect_ratios: tuple[str, ...] = ()
    params: dict[str, Any] = field(default_factory=dict)

    def cost_usd(self, duration: int) -> float:
        return round(self.usd_per_sec * duration, 3)

    def build_request(
        self, prompt: str, start_url: str, end_url: str, duration: int, width: int, height: int
    ) -> dict[str, Any]:
        if duration not in self.durations:
            raise ValueError(f"{self.label} unterstützt keine Länge von {duration} Sekunden.")
        formatted: Any = {"int": duration, "str": str(duration), "seconds": f"{duration}s"}[
            self.duration_format
        ]
        request = {
            **self.params,
            "prompt": prompt,
            self.start_field: start_url,
            self.end_field: end_url,
            "duration": formatted,
        }
        if self.aspect_ratios:
            request["aspect_ratio"] = min(
                self.aspect_ratios, key=lambda r: abs(_ratio(r) - width / height)
            )
        return request


def _ratio(text: str) -> float:
    w, h = text.split(":")
    return int(w) / int(h)


_COMMON_RATIOS = ("16:9", "4:3", "1:1", "3:4", "9:16", "21:9")

# Parameters and prices follow each model's official page on fal.ai (see PRICES_CHECKED_ON).
# Audio is switched off wherever possible: it costs extra and would clash with the clips' sound.
CLOUD_MODELS: dict[str, CloudModel] = {
    m.key: m
    for m in (
        CloudModel(
            key="veo-3.1-lite",
            label="Veo 3.1 Lite",
            note="Google · am günstigsten, gut zum Ausprobieren",
            endpoint="fal-ai/veo3.1/lite/first-last-frame-to-video",
            start_field="first_frame_url",
            end_field="last_frame_url",
            durations=(4, 6, 8),
            usd_per_sec=0.03,
            duration_format="seconds",
            params={"resolution": "720p", "generate_audio": False, "aspect_ratio": "auto"},
        ),
        CloudModel(
            key="pixverse-v6",
            label="PixVerse V6 Transition",
            note="Speziell für Übergänge gemacht",
            endpoint="fal-ai/pixverse/v6/transition",
            start_field="first_image_url",
            end_field="end_image_url",
            durations=(3, 5, 8),
            usd_per_sec=0.045,
            aspect_ratios=(*_COMMON_RATIOS, "2:3", "3:2"),
            params={"resolution": "720p", "generate_audio_switch": False},
        ),
        CloudModel(
            key="minimax-h3",
            label="MiniMax H3",
            note="MiniMax · günstig",
            endpoint="minimax/h3/image-to-video",
            start_field="image_url",
            end_field="end_image_url",
            durations=(5, 8),
            usd_per_sec=0.06,
            params={"resolution": "768P"},
        ),
        CloudModel(
            key="luma-ray-3.2",
            label="Luma Ray 3.2",
            note="Immer 5 Sekunden",
            endpoint="luma/agent/ray/v3.2/image-to-video",
            start_field="image_url",
            end_field="end_image_url",
            durations=(5,),
            usd_per_sec=0.06,
            duration_format="seconds",
            aspect_ratios=_COMMON_RATIOS,
            params={"resolution": "720p"},
        ),
        CloudModel(
            key="kling-o3",
            label="Kling O3 Standard",
            note="Mittlere Preisklasse",
            endpoint="fal-ai/kling-video/o3/standard/image-to-video",
            start_field="image_url",
            end_field="end_image_url",
            durations=(3, 5, 8),
            usd_per_sec=0.084,
            duration_format="str",
            params={"generate_audio": False},
        ),
        CloudModel(
            key="wan-3.0",
            label="Wan 3.0",
            note="Alibaba · mittlere Preisklasse",
            endpoint="alibaba/wan-3.0/image-to-video",
            start_field="start_image_url",
            end_field="end_image_url",
            durations=(3, 5, 8),
            usd_per_sec=0.10,
            params={"resolution": "720p", "audio": False, "aspect_ratio": "adaptive"},
        ),
        CloudModel(
            key="seedance-2.0-mini",
            label="Seedance 2.0 Mini",
            note="ByteDance · kleine Seedance-Version",
            endpoint="bytedance/seedance-2.0/mini/image-to-video",
            start_field="image_url",
            end_field="end_image_url",
            durations=(4, 5, 8),
            usd_per_sec=0.155,
            duration_format="str",
            params={
                "resolution": "720p",
                "generate_audio": False,
                "aspect_ratio": "auto",
                "codec": "H264",
            },
        ),
        CloudModel(
            key="kling-4",
            label="Kling 4.0",
            note="Neue Kling-Generation · teurer",
            endpoint="kling/v4/image-to-video",
            start_field="start_image_url",
            end_field="end_image_url",
            durations=(3, 5, 8),
            usd_per_sec=0.157,
            params={"resolution": "720p"},
        ),
        CloudModel(
            key="seedance-2.6-flash",
            label="Seedance 2.6 Flash",
            note="ByteDance · neueste Seedance-Generation, am teuersten",
            endpoint="bytedance/seedance-2.6/flash/image-to-video",
            start_field="image_url",
            end_field="end_image_url",
            durations=(4, 5, 8),
            usd_per_sec=0.203,
            duration_format="str",
            params={
                "resolution": "720p",
                "generate_audio": False,
                "aspect_ratio": "auto",
                "codec": "H264",
            },
        ),
    )
}


class SpendingLedger:
    """Local estimate of cloud spending, used to enforce the user's monthly limit."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def _load(self) -> list[dict[str, Any]]:
        try:
            entries = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        return entries if isinstance(entries, list) else []

    def _save(self, entries: list[dict[str, Any]]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(entries, indent=1), encoding="utf-8")
        tmp.replace(self._path)

    def month_total(self) -> float:
        month = datetime.now().strftime("%Y-%m")
        return round(sum(e["usd"] for e in self._load() if e["at"].startswith(month)), 3)

    def ensure_within(self, limit_usd: float, cost_usd: float) -> None:
        spent = self.month_total()
        if spent + cost_usd > limit_usd + 1e-9:
            raise CloudError(
                f"Monatslimit erreicht: {spent:.2f} $ von {limit_usd:.2f} $ sind verbraucht, "
                f"dieser Übergang kostet ca. {cost_usd:.2f} $. Es wurde nichts berechnet."
            )

    def add(self, entry_id: str, model: str, usd: float) -> None:
        at = datetime.now().isoformat(timespec="seconds")
        self._save([*self._load(), {"id": entry_id, "at": at, "model": model, "usd": usd}])

    def remove(self, entry_id: str) -> None:
        self._save([e for e in self._load() if e.get("id") != entry_id])


def default_ledger() -> SpendingLedger:
    env_dir = os.environ.get("RUBY_AI_CACHE_DIR")
    base = Path(env_dir).expanduser().parent if env_dir else Path.home() / ".cache" / "ruby-ai"
    return SpendingLedger(base / "cloud-usage.json")


def _explain_http_error(status: int, body: str) -> CloudError:
    lowered = body.lower()
    if "content_policy" in lowered:
        return CloudError(
            "Der Anbieter hat die Bilder oder den Text wegen seiner Inhaltsregeln abgelehnt. "
            "Bitte einen anderen Schnittpunkt, Text oder ein anderes Modell probieren."
        )
    if any(word in lowered for word in ("balance", "exhausted", "user is locked")):
        return CloudError(
            "Dein fal.ai-Guthaben ist aufgebraucht. Bitte auf fal.ai unter „Billing“ aufladen."
        )
    if status in (401, 403):
        return CloudError(
            "fal.ai akzeptiert den API-Schlüssel nicht. Bitte in ruby.ai neu eintragen."
        )
    if status == 429:
        return CloudError("fal.ai ist gerade ausgelastet. Bitte in ein paar Minuten nochmal.")
    if status >= 500:
        return CloudError(
            "Das Modell hatte einen Serverfehler. Fehlgeschlagene Videos berechnet fal.ai nicht. "
            "Bitte nochmal versuchen oder ein anderes Modell wählen."
        )
    return CloudError(f"fal.ai meldet einen Fehler ({status}): {body.strip()[:300]}")


class FalClient:
    """Minimal fal.ai REST client (upload, queue submit, poll, download)."""

    def __init__(self, api_key: str) -> None:
        if not api_key.strip():
            raise CloudError("Es ist noch kein fal.ai-Schlüssel hinterlegt.")
        self._auth = {"Authorization": f"Key {api_key.strip()}", "User-Agent": _USER_AGENT}

    def _json(
        self, method: str, url: str, payload: dict[str, Any] | None = None, **headers: str
    ) -> dict[str, Any]:
        # The key must never leave fal's own API hosts, even if a response contained other URLs.
        if not url.startswith((QUEUE_URL + "/", REST_URL + "/")):
            raise CloudError("fal.ai hat eine unerwartete Adresse geliefert. Abgebrochen.")
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={**self._auth, "Content-Type": "application/json", **headers},
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            raise _explain_http_error(exc.code, body) from exc
        except http.client.HTTPException as exc:
            raise ConnectionError(f"Unvollständige Antwort: {exc}") from exc

    def upload_jpeg(self, path: Path) -> str:
        try:
            target = self._json(
                "POST",
                f"{REST_URL}/storage/upload/initiate?storage_type=gcs",
                {"content_type": "image/jpeg", "file_name": "frame.jpg"},
                **{"X-Fal-Object-Lifecycle-Preference": _LIFECYCLE},
            )
            request = urllib.request.Request(
                target["upload_url"],
                data=path.read_bytes(),
                method="PUT",
                headers={"Content-Type": "image/jpeg", "User-Agent": _USER_AGENT},
            )
            with urllib.request.urlopen(request, timeout=120):
                return str(target["file_url"])
        except OSError as exc:
            raise CloudError(
                f"Die Bilder konnten nicht zu fal.ai hochgeladen werden ({exc}). "
                "Bitte Internetverbindung prüfen. Es wurde nichts berechnet."
            ) from exc

    def submit(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Queue a paid request. Never retried, so a request cannot be billed twice."""
        return self._json(
            "POST",
            f"{QUEUE_URL}/{endpoint}",
            payload,
            **{"X-Fal-Object-Lifecycle-Preference": _LIFECYCLE},
        )

    def wait(self, queued: dict[str, Any], on_wait: Callable[[str, int], None]) -> dict[str, Any]:
        """Poll until finished and return the model output, tolerating short network drops."""
        started = time.monotonic()
        failures = 0
        while True:
            elapsed = int(time.monotonic() - started)
            if elapsed > MAX_WAIT_SEC:
                raise CloudError("Das Modell hat nach 30 Minuten kein Ergebnis geliefert.")
            try:
                state = str(self._json("GET", queued["status_url"]).get("status"))
                failures = 0
            except (CloudError, OSError, ValueError) as exc:
                # A hiccup while asking for the status says nothing about the paid job itself.
                state = ""
                failures += 1
                if failures >= 20:
                    raise self._lost_connection() from exc
            if state == "COMPLETED":
                return self._fetch_result(queued["response_url"])
            if state:
                on_wait(state, elapsed)
            time.sleep(POLL_INTERVAL_SEC)

    @staticmethod
    def _lost_connection() -> CloudError:
        return CloudError(
            "Die Verbindung zu fal.ai ist abgebrochen. Das Video wird dort eventuell "
            "noch fertig, du findest es auf fal.ai unter „Requests“."
        )

    def _fetch_result(self, url: str) -> dict[str, Any]:
        for _ in range(10):
            try:
                return self._json("GET", url)
            except CloudError as exc:
                raise ModelFailedError(str(exc)) from exc
            except (OSError, ValueError):
                time.sleep(POLL_INTERVAL_SEC)
        raise self._lost_connection()

    def cancel(self, queued: dict[str, Any]) -> None:
        try:
            self._json("PUT", queued["cancel_url"])
        except (CloudError, OSError, KeyError, ValueError):
            pass


def download_video(url: str, target: Path) -> Path:
    """Download a paid result, retrying because it would otherwise be lost."""
    if urllib.parse.urlparse(url).scheme != "https" and not url.startswith(QUEUE_URL + "/"):
        raise CloudError("fal.ai hat eine unerwartete Video-Adresse geliefert.")
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    for attempt in range(5):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as response, part.open("wb") as out:
                while chunk := response.read(1 << 20):
                    out.write(chunk)
                expected = response.headers.get("Content-Length")
                if expected and out.tell() != int(expected):
                    raise ConnectionError("Download unvollständig")
            part.replace(target)
            return target
        except (OSError, http.client.HTTPException) as exc:
            if attempt == 4:
                raise CloudError(
                    f"Das fertige Video konnte nicht geladen werden. Hier ist es noch: {url}"
                ) from exc
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")
