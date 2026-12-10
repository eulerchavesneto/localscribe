# coding: utf-8
"""LocalScribe — a private audio/video transcription desktop app.

Transcribes local media files or online videos with OpenAI's Whisper models,
running entirely on your machine. Nothing is ever uploaded to a third-party API.

Highlights
----------
- `faster-whisper` backend (CTranslate2): roughly 4x faster and far lighter on
  VRAM than the reference `openai-whisper`, with no PyTorch dependency.
- GPU acceleration that actually works: CUDA detection, automatic precision
  selection based on available VRAM, and a clear diagnosis when the GPU cannot
  be used.
- Voice Activity Detection (VAD) to skip silence and reduce hallucinations.
- Real per-file progress instead of an indeterminate spinner.
- Export to .txt, .srt, .vtt and .json.
- Cancellable batches.
- Resilient downloader: playlist expansion, automatic retry on intermittent
  HTTP 403s, and error messages a human can act on.
- FFmpeg is optional — decoding goes through PyAV.

Three modes share the same model, precision and GPU handling:

- Files & URLs: local media files and links supported by yt-dlp.
- Course: a whole Panda Video course from a manifest.json, one Markdown file
  per lesson plus one per module (see course_transcribe.py, also a CLI).
- Telegram: the videos and audios of a group you belong to, keeping the
  downloaded videos (see telegram_transcribe.py, also a CLI).
"""

import asyncio
import atexit
import ctypes
import datetime
import faulthandler
import gc
import importlib.util
import json
import os
import platform
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
import traceback
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import filedialog
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# --- Error log ----------------------------------------------------------------
#
# Started with pythonw.exe (no console), Python has nowhere to print: a traceback
# vanishes and a native crash in CUDA/CTranslate2 just closes the window. So
# everything printed on stdout/stderr also goes to a log file, uncaught errors
# are written there with the time, faulthandler dumps the stack on a native
# crash, and a marker file tells the next start that the last one never reached
# a normal exit (crash, or killed from outside, e.g. Windows out of memory).

LOG_DIR = Path.home() / ".localscribe_logs"
LOG_FILE = LOG_DIR / "localscribe.log"
LOG_MAX_BYTES = 5 * 1024 * 1024  # past this, the log is moved to localscribe.old.log
RUNNING_FLAG = LOG_DIR / "running.flag"
_log_handle = None


class _Tee:
    """A stdout/stderr stand-in that writes to the log and, if there is one, to the console."""

    def __init__(self, log, console) -> None:
        self._log, self._console = log, console
        self.encoding = "utf-8"

    def write(self, text: str) -> int:
        for stream in (self._log, self._console):
            if stream is not None:
                try:
                    stream.write(text)
                except Exception:
                    pass
        return len(text)

    def flush(self) -> None:
        for stream in (self._log, self._console):
            if stream is not None:
                try:
                    stream.flush()
                except Exception:
                    pass

    def isatty(self) -> bool:
        return False

    def fileno(self) -> int:
        return (self._console or self._log).fileno()


def log_line(text: str) -> None:
    """Writes one timestamped line to the log (no-op if the log could not be opened)."""
    if _log_handle is None:
        return
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        _log_handle.write(f"[{stamp}] {text}\n")
        _log_handle.flush()
    except Exception:
        pass


def log_exception(where: str, exc_type, exc_value, exc_tb) -> None:
    log_line(f"UNCAUGHT ERROR in {where}:\n"
             + "".join(traceback.format_exception(exc_type, exc_value, exc_tb)).rstrip())


def setup_error_log() -> bool:
    """Opens the log and installs the hooks. Returns True if the previous run ended abnormally."""
    global _log_handle
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        if LOG_FILE.is_file() and LOG_FILE.stat().st_size > LOG_MAX_BYTES:
            LOG_FILE.replace(LOG_DIR / "localscribe.old.log")
        _log_handle = open(LOG_FILE, "a", encoding="utf-8", errors="replace", buffering=1)
    except OSError:
        return False
    sys.stdout = _Tee(_log_handle, sys.stdout)
    sys.stderr = _Tee(_log_handle, sys.stderr)
    # On Windows faulthandler also reports some exceptions that the C++ code catches
    # itself (e.g. "code 0xe06d7363") and the program goes on; only a dump with no
    # "exited normally" line after it is a real crash.
    faulthandler.enable(file=_log_handle, all_threads=True)

    previous_crashed = RUNNING_FLAG.is_file()
    log_line("=" * 70)
    log_line(f"LocalScribe started (pid {os.getpid()}, Python {platform.python_version()}, "
             f"{sys.executable})")
    if previous_crashed:
        log_line("The previous run did not exit normally (crash, or the process was killed).")
    try:
        RUNNING_FLAG.write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        pass

    sys.excepthook = _uncaught_in_main_thread
    threading.excepthook = lambda a: log_exception(
        f"thread {a.thread.name if a.thread else '?'}", a.exc_type, a.exc_value, a.exc_traceback)
    atexit.register(_log_normal_exit)
    return previous_crashed


_exit_reason = "exited normally"


def _uncaught_in_main_thread(exc_type, exc_value, exc_tb) -> None:
    global _exit_reason
    _exit_reason = "closed by the error above"
    log_exception("main thread", exc_type, exc_value, exc_tb)


def _log_normal_exit() -> None:
    log_line(f"LocalScribe {_exit_reason}.")
    try:
        RUNNING_FLAG.unlink()
    except OSError:
        pass


_previous_run_crashed = setup_error_log() if __name__ == "__main__" else False

# --- CUDA DLL bootstrap (must run BEFORE ctranslate2 is imported) ------------
#
# The `nvidia-cublas-cu12` / `nvidia-cudnn-cu12` wheels drop their DLLs inside
# site-packages but never add them to the PATH. CTranslate2 loads them through
# LoadLibrary, which searches the PATH, so `os.add_dll_directory` alone is not
# enough — the PATH entry is what makes the difference.

CUDA_DLL_PACKAGES = ("cublas", "cudnn", "cuda_nvrtc")
REQUIRED_CUDA_DLLS = ("cublas64_12.dll", "cudnn64_9.dll")


def _nvidia_package_bin(pkg: str) -> Optional[Path]:
    """Locate the `bin` directory of an `nvidia-*` wheel, venv or global."""
    try:
        spec = importlib.util.find_spec(f"nvidia.{pkg}")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.submodule_search_locations:
        candidate = Path(list(spec.submodule_search_locations)[0]) / "bin"
        if candidate.is_dir():
            return candidate
    fallback = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia" / pkg / "bin"
    return fallback if fallback.is_dir() else None


def _bootstrap_cuda_dlls() -> None:
    if sys.platform != "win32":
        return
    for pkg in CUDA_DLL_PACKAGES:
        bin_dir = _nvidia_package_bin(pkg)
        if bin_dir is None:
            continue
        os.add_dll_directory(str(bin_dir))
        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


_bootstrap_cuda_dlls()


# --- Dependency check (no automatic installation) ----------------------------
#
# v1 used to `pip install torch` on its own, which on Windows pulls the CPU-only
# wheel and made "GPU acceleration" silently impossible. Installation is now
# explicit and documented in requirements.txt.

REQUIRED_MODULES = {
    "faster_whisper": "faster-whisper",
    "yt_dlp": "yt-dlp",
    "yt_dlp_ejs": "yt-dlp-ejs",
    "tkinterdnd2": "tkinterdnd2",
    "customtkinter": "customtkinter",
}


def check_dependencies() -> None:
    missing = [pkg for mod, pkg in REQUIRED_MODULES.items()
               if importlib.util.find_spec(mod) is None]
    if not missing:
        return
    from tkinter import messagebox
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror(
        "Missing Dependencies",
        "The following packages are not installed:\n\n"
        f"    {', '.join(missing)}\n\n"
        "Install them with:\n\n"
        f"    {Path(sys.executable).name} -m pip install -r requirements.txt\n\n"
        f"Interpreter in use:\n{sys.executable}",
    )
    sys.exit(1)


check_dependencies()

import customtkinter as ctk  # noqa: E402
import yt_dlp  # noqa: E402
import course_transcribe as course  # noqa: E402  (course mode; also a command-line tool)
from faster_whisper import WhisperModel  # noqa: E402
from tkinterdnd2 import TkinterDnD  # noqa: E402


# --- JavaScript runtime detection --------------------------------------------
#
# YouTube only hands out media URLs to clients that can solve a JavaScript
# challenge (the "n challenge"). That needs two things: the yt-dlp-ejs package
# (the solver) and a JavaScript runtime on the system. Without both, downloads
# fail misleadingly — sometimes "Requested format is not available", sometimes
# "HTTP Error 403: Forbidden" — and the failure is intermittent, because yt-dlp
# falls back to JS-less YouTube clients that occasionally still return
# something.
#
# Crucially, "a runtime is installed" is NOT the same as "a runtime yt-dlp can
# use": each runtime carries a minimum supported version. Checking only for the
# executable (the old `shutil.which` approach) reports success for, say, Node 18
# while yt-dlp rejects it and silently degrades to JS-less extraction. The
# minimum versions are read straight from yt-dlp so this never drifts out of
# sync with the installed release.

# Every runtime yt-dlp knows about is enabled; yt-dlp defaults to Deno alone.
JS_RUNTIMES = {"deno": {}, "node": {}, "bun": {}, "quickjs": {}}


@dataclass
class JsRuntimeStatus:
    name: str = ""        # usable runtime, or "" when there is none
    problem: str = ""     # why there is none, ready to show to the user

    @property
    def ok(self) -> bool:
        return bool(self.name)


def _format_version(version: Sequence[int]) -> str:
    return ".".join(str(part) for part in version)


def detect_js_runtime() -> JsRuntimeStatus:
    """Find a JavaScript runtime that yt-dlp will actually accept.

    Runs the `--version` probe of every runtime yt-dlp supports, so an installed
    but too-old runtime is reported as such instead of passing as usable.
    """
    from yt_dlp.globals import supported_js_runtimes

    outdated: List[str] = []
    for name, runtime_cls in supported_js_runtimes.value.items():
        if runtime_cls is None:
            continue
        try:
            info = runtime_cls().info
        except Exception:  # a broken runtime must never take the app down
            continue
        if info is None:
            continue  # not installed
        if info.supported:
            return JsRuntimeStatus(name=name)
        minimum = _format_version(getattr(runtime_cls, "MIN_SUPPORTED_VERSION", ()))
        outdated.append(f"{info.name} {info.version} (needs {minimum} or newer)")

    if outdated:
        return JsRuntimeStatus(problem=(
            "A JavaScript runtime was found, but it is too old for yt-dlp:\n\n"
            + "\n".join(f"    • {item}" for item in outdated)
            + "\n\nUpgrade it, or install one of the alternatives below."))
    return JsRuntimeStatus(problem="No JavaScript runtime was found.")


JS_RUNTIME_HELP = (
    "YouTube requires a JavaScript runtime to release its media URLs. Without "
    "one, downloads fail with errors like 'Requested format is not available' "
    "or 'HTTP Error 403'.\n\n"
    "Install any one of these and restart the app — it detects them "
    "automatically:\n\n"
    "    • Node.js 22 or newer — https://nodejs.org\n"
    "    • Deno 2.3 or newer — https://deno.com\n"
    "    • Bun 1.2.11 or newer — https://bun.sh\n\n"
    "Transcribing local files keeps working normally without a runtime."
)


# --- Device detection --------------------------------------------------------

@dataclass
class DeviceInfo:
    device: str = "cpu"      # "cuda" or "cpu"
    gpu_name: str = ""
    total_vram_mb: int = 0
    problem: str = ""        # why the GPU could not be used

    @property
    def is_cuda(self) -> bool:
        return self.device == "cuda"

    @property
    def vram_known(self) -> bool:
        """False when the VRAM query failed and the budget is a guess."""
        return self.total_vram_mb > 0

    @property
    def usable_vram_mb(self) -> int:
        """Total VRAM minus headroom for the desktop and browser."""
        return max(self.total_vram_mb - 600, 0)

    def describe(self) -> str:
        if not self.is_cuda:
            cores = os.cpu_count() or "?"
            return f"CPU ({cores} cores)" + (f" — {self.problem}" if self.problem else "")
        if self.vram_known:
            return f"GPU: {self.gpu_name} — {self.total_vram_mb / 1024:.1f} GB VRAM"
        return f"GPU: {self.gpu_name} — VRAM unknown"


def _run_hidden(args: List[str], timeout: int = 8) -> str:
    """Run a command without flashing a console window on Windows."""
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=timeout,
                             creationflags=flags)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _query_gpu() -> Tuple[str, int]:
    out = _run_hidden(["nvidia-smi", "--query-gpu=name,memory.total",
                       "--format=csv,noheader,nounits"])
    if not out:
        return "CUDA GPU", 0
    name, _, mem = out.splitlines()[0].partition(",")
    try:
        return name.strip(), int(mem.strip())
    except ValueError:
        return name.strip(), 0


def detect_device() -> DeviceInfo:
    """Work out whether CUDA is usable and, if not, explain why."""
    import ctranslate2

    try:
        cuda_count = ctranslate2.get_cuda_device_count()
    except Exception as exc:  # pragma: no cover - environment dependent
        return DeviceInfo(problem=f"CTranslate2 could not query CUDA: {exc}")

    if cuda_count < 1:
        return DeviceInfo(problem="no NVIDIA GPU detected")

    # CTranslate2 only loads cuBLAS/cuDNN on the first inference call. Without
    # this probe the user would discover a missing DLL halfway through a batch.
    if sys.platform == "win32":
        for dll in REQUIRED_CUDA_DLLS:
            try:
                ctypes.WinDLL(dll)
            except OSError:
                return DeviceInfo(problem=(
                    f"GPU detected, but {dll} is missing. "
                    "Install: pip install nvidia-cublas-cu12 nvidia-cudnn-cu12"))

    name, vram = _query_gpu()
    return DeviceInfo(device="cuda", gpu_name=name, total_vram_mb=vram)


# --- Model catalogue ---------------------------------------------------------
#
# VRAM in MiB, measured on an RTX 3050 4GB (weights + activations, beam_size=5).
# Values marked ~ are extrapolated from the measured ones.

MODELS: Dict[str, Dict[str, int]] = {
    "tiny":            {"float16": 400,  "int8_float16": 300},   # ~
    "base":            {"float16": 500,  "int8_float16": 350},   # ~
    "small":           {"float16": 727,  "int8_float16": 455},   # measured
    "medium":          {"float16": 2079, "int8_float16": 1087},  # measured
    "distil-large-v3": {"float16": 1600, "int8_float16": 950},   # ~
    "large-v3-turbo":  {"float16": 2215, "int8_float16": 1199},  # measured
    "large-v2":        {"float16": 3735, "int8_float16": 2071},  # ~ (same as v3)
    "large-v3":        {"float16": 3735, "int8_float16": 2071},  # measured
}

DEFAULT_MODEL = "large-v3-turbo"
AUTO_PRECISION = "Auto"

CPU_COMPUTE_TYPES = ["int8", "float32"]
CUDA_COMPUTE_TYPES = ["float16", "int8_float16", "int8", "float32"]


def auto_compute_type(model: str, dev: DeviceInfo) -> str:
    """Pick the fastest precision that still fits in the available VRAM.

    When the VRAM budget is unknown the conservative choice wins: an unknown
    budget is not a large one, and guessing float16 here is how a 4 GB card ends
    up thrashing halfway through a batch.
    """
    if not dev.is_cuda:
        return "int8"
    if not dev.vram_known:
        return "int8_float16"
    budget = dev.usable_vram_mb
    needs = MODELS.get(model, MODELS[DEFAULT_MODEL])
    if needs["float16"] <= budget:
        return "float16"
    return "int8_float16"  # best effort; the UI has already warned


def vram_estimate_mb(model: str, compute_type: str) -> int:
    needs = MODELS.get(model)
    if not needs:
        return 0
    return needs.get(compute_type, needs["float16"])


# --- Output formats ----------------------------------------------------------

@dataclass
class Segment:
    start: float
    end: float
    text: str


def _timestamp(seconds: float, sep: str) -> str:
    ms = max(int(round(seconds * 1000)), 0)
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{ms:03d}"


def to_txt(segments: List[Segment], text: str) -> str:
    return text + "\n"


def to_srt(segments: List[Segment], text: str) -> str:
    blocks = []
    for index, seg in enumerate(segments, start=1):
        blocks.append(f"{index}\n"
                      f"{_timestamp(seg.start, ',')} --> {_timestamp(seg.end, ',')}\n"
                      f"{seg.text}\n")
    return "\n".join(blocks)


def to_vtt(segments: List[Segment], text: str) -> str:
    blocks = ["WEBVTT\n"]
    for seg in segments:
        blocks.append(f"{_timestamp(seg.start, '.')} --> {_timestamp(seg.end, '.')}\n"
                      f"{seg.text}\n")
    return "\n".join(blocks)


def to_json(segments: List[Segment], text: str) -> str:
    payload = {
        "text": text,
        "segments": [{"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text}
                     for s in segments],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


WRITERS: Dict[str, Callable[[List[Segment], str], str]] = {
    "txt": to_txt, "srt": to_srt, "vtt": to_vtt, "json": to_json,
}


# --- Transcription backends --------------------------------------------------

class Cancelled(Exception):
    """Raised when the user aborts processing."""


@dataclass
class TranscriptionResult:
    text: str
    segments: List[Segment]
    language: str
    duration: float


class FasterWhisperBackend:
    """Default backend: CTranslate2, no PyTorch."""

    name = "faster-whisper"

    def __init__(self) -> None:
        self._model: Optional[WhisperModel] = None
        self._key: Tuple[str, str, str] = ("", "", "")

    def load(self, model_name: str, device: str, compute_type: str) -> None:
        key = (model_name, device, compute_type)
        if self._model is not None and key == self._key:
            return
        self.unload()  # never hold two models in VRAM at once
        self._model = WhisperModel(model_name, device=device, compute_type=compute_type)
        self._key = key

    @property
    def model(self) -> "WhisperModel":
        """The loaded model, for the course and Telegram batches that drive it directly."""
        assert self._model is not None, "load() must be called first"
        return self._model

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            self._key = ("", "", "")
            gc.collect()

    def transcribe(self, path: Path, language: Optional[str], task: str, vad: bool,
                   on_progress: Callable[[float], None],
                   cancel: threading.Event) -> TranscriptionResult:
        assert self._model is not None, "load() must be called before transcribe()"
        segment_iter, info = self._model.transcribe(
            str(path),
            language=language,
            task=task,
            beam_size=5,
            vad_filter=vad,
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=False,  # fewer repetitions on long audio
        )
        collected: List[Segment] = []
        total = info.duration or 0.0
        for seg in segment_iter:
            if cancel.is_set():
                raise Cancelled()
            collected.append(Segment(seg.start, seg.end, seg.text.strip()))
            if total > 0:
                on_progress(min(seg.end / total * 100.0, 100.0))
        on_progress(100.0)
        text = " ".join(s.text for s in collected).strip()
        return TranscriptionResult(text, collected, info.language or "", total)


class OpenAIWhisperBackend:
    """Legacy backend. Only offered in the UI when `openai-whisper` is present."""

    name = "openai-whisper"

    def __init__(self) -> None:
        self._model: Any = None
        self._key: Tuple[str, str] = ("", "")

    @staticmethod
    def available() -> bool:
        return (importlib.util.find_spec("whisper") is not None
                and importlib.util.find_spec("torch") is not None)

    def load(self, model_name: str, device: str, compute_type: str) -> None:
        import whisper
        key = (model_name, device)
        if self._model is not None and key == self._key:
            return
        self.unload()
        self._model = whisper.load_model(model_name, device=device)
        self._key = key

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            self._key = ("", "")
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    def transcribe(self, path: Path, language: Optional[str], task: str, vad: bool,
                   on_progress: Callable[[float], None],
                   cancel: threading.Event) -> TranscriptionResult:
        assert self._model is not None, "load() must be called before transcribe()"
        result = self._model.transcribe(
            str(path), language=language, task=task,
            fp16=(self._key[1] == "cuda"),  # fp16 only makes sense on GPU
        )
        if cancel.is_set():
            raise Cancelled()
        segments = [Segment(s["start"], s["end"], s["text"].strip())
                    for s in result.get("segments", [])]
        on_progress(100.0)
        duration = segments[-1].end if segments else 0.0
        return TranscriptionResult(result["text"].strip(), segments,
                                   result.get("language", ""), duration)


BACKENDS = {cls.name: cls for cls in (FasterWhisperBackend, OpenAIWhisperBackend)}


# --- Media download (yt-dlp) --------------------------------------------------

URL_PATTERN = re.compile(r"^https?://", re.IGNORECASE)

# A URL copied from inside a playlist carries `list=...` even when the intent is
# just that one video — the normal case for anything copied out of "Watch
# later". Personal playlists are private and need a login to enumerate; since
# this app downloads without credentials, offering to expand them would only
# produce an error.
PLAYLIST_ID_PATTERN = re.compile(r"[?&]list=([^&]+)")
PRIVATE_PLAYLIST_IDS = frozenset({"WL", "LL"})  # Watch later, Liked videos


def is_expandable_playlist(url: str) -> bool:
    match = PLAYLIST_ID_PATTERN.search(url)
    return bool(match) and match.group(1) not in PRIVATE_PLAYLIST_IDS


YDL_ERROR_HINTS = (
    (("requested format is not available", "no video formats", "requested format"),
     "YouTube did not release any audio track for this video.\n\n"
     "The usual cause is a missing JavaScript runtime, needed to solve "
     "YouTube's signature challenge. Install Node.js 22+ (https://nodejs.org) "
     "or Deno and restart the app — it detects them automatically.\n\n"
     "If a runtime is already installed, update yt-dlp:\n"
     "    pip install -U yt-dlp"),
    (("sign in to confirm", "not a bot", "confirm you're not a bot"),
     "YouTube flagged these requests as automated.\n\n"
     "This is bot detection, not a temporary glitch — retrying usually will "
     "not help. It normally clears on its own after a while, and is more "
     "likely if many videos were downloaded in quick succession.\n\n"
     "If it persists, YouTube is asking for an authenticated session, which "
     "this app deliberately does not provide."),
    (("http error 403", "forbidden"),
     "YouTube refused to serve the media file (HTTP 403).\n\n"
     "Extraction worked, so this is not a network problem — YouTube is "
     "rejecting the download itself. That normally means it is demanding a "
     "Proof-of-Origin token for the player clients being used.\n\n"
     "This app already works around it by preferring clients that are exempt. "
     "Seeing this error anyway suggests YouTube widened the requirement, and "
     "the workaround needs revisiting:\n"
     "    https://github.com/yt-dlp/yt-dlp/wiki/PO-Token-Guide"),
    (("private video", "members-only", "join this channel"),
     "Private or members-only video. This app downloads without signing in, "
     "so there is no way to reach it."),
    (("video unavailable", "removed by the uploader"),
     "Video unavailable or removed."),
    (("age-restricted", "age restricted", "inappropriate"),
     "Age-restricted video. This app downloads without signing in, so there is "
     "no way to reach it."),
    (("unable to download webpage", "getaddrinfo", "timed out", "connection"),
     "Network failure while contacting the server. Check your connection."),
)


def friendly_download_error(exc: Exception) -> str:
    """Explain a download failure without throwing away the evidence.

    The hint is the actionable part, but it is a guess based on substring
    matching. Returning it alone hides which error actually occurred, so the
    raw message is always appended — a wrong guess then costs a reader a few
    seconds instead of sending them after the wrong problem.
    """
    raw = str(exc).strip()
    low = raw.lower()
    for needles, hint in YDL_ERROR_HINTS:
        if any(needle in low for needle in needles):
            return f"{hint}\n\nTechnical detail:\n{raw}"
    return raw or "Unknown download failure."


class QuietLogger:
    """Trim yt-dlp noise without hiding diagnostics.

    `debug`/`info` are dropped (that is the progress feed, which already drives
    the UI progress bar). Warnings and errors still reach the terminal,
    deduplicated: they are what say things like "no JavaScript runtime found",
    without which an unavailable-format error is impossible to diagnose.
    Deduplication stops a batch of N tasks from repeating the same line 2N times.
    """

    def __init__(self) -> None:
        self._seen: set = set()

    def _emit(self, level: str, msg: str) -> None:
        if msg not in self._seen:
            self._seen.add(msg)
            print(f"[yt-dlp {level}] {msg}", file=sys.stderr)

    def debug(self, msg: str) -> None: pass
    def info(self, msg: str) -> None: pass
    def warning(self, msg: str) -> None: self._emit("warning", msg)
    def error(self, msg: str) -> None: self._emit("error", msg)


def base_ydl_opts() -> Dict[str, Any]:
    return {
        "quiet": True,
        "no_warnings": False,  # warnings are the diagnosis; QuietLogger filters them
        "noprogress": True,    # progress drives the UI bar, not stdout
        "logger": QuietLogger(),
        "js_runtimes": JS_RUNTIMES,
    }


# YouTube now enforces Proof-of-Origin (PO) tokens on Google Video Server (GVS)
# requests for its default player clients. Extraction still succeeds — yt-dlp
# gets the format URLs — but fetching the actual media returns
# "unable to download video data: HTTP Error 403: Forbidden". Because the
# extraction step works, the failure looks like a transient network problem
# rather than the policy change it is.
#
# Per yt-dlp's PO Token Guide, some clients are exempt from the GVS token
# requirement. Measured against a spread of videos: `web_embedded` and `mweb`
# succeeded on every one, while the defaults (and `android_vr`) failed on all
# but the oldest; `ios` returned no formats. The rest are ordered fallbacks —
# yt-dlp walks the list until a client yields a usable stream.
#
# The alternative is a PO token provider plugin (bgutil-ytdlp-pot-provider),
# which is heavier: an extra dependency plus a helper service.
#
# December 2026: the forced list above started failing on every video with
# "Sign in to confirm you're not a bot" / "The page needs to be reloaded",
# while yt-dlp's own default clients extracted and downloaded the same videos
# without a 403. So the list is now empty, which leaves the choice to yt-dlp.
# If 403s come back, put the forced list back here as a fallback to try.
YOUTUBE_PLAYER_CLIENTS: List[str] = []


def build_ydl_opts(temp_dir: Path, hook: Optional[Callable] = None) -> Dict[str, Any]:
    """Download the audio track only, with no post-processing.

    There is deliberately no FFmpegExtractAudio postprocessor: `faster-whisper`
    decodes m4a/webm directly through PyAV and resamples to 16 kHz mono in
    memory. That removes the FFmpeg requirement and avoids writing a huge WAV to
    disk.
    """
    opts: Dict[str, Any] = {
        **base_ydl_opts(),
        "format": "bestaudio/best",
        "outtmpl": str(temp_dir / "%(id)s.%(ext)s"),  # id is short and always valid
        "noplaylist": True,  # playlists are expanded explicitly from the UI
        "retries": 5,
        "fragment_retries": 5,
        "socket_timeout": 30,
        "nocheckcertificate": False,
    }
    if YOUTUBE_PLAYER_CLIENTS:
        # Scoped to the youtube extractor; other sites are unaffected.
        opts["extractor_args"] = {"youtube": {"player_client": YOUTUBE_PLAYER_CLIENTS}}
    if hook is not None:
        opts["progress_hooks"] = [hook]
    return opts


def downloaded_filepath(ydl: "yt_dlp.YoutubeDL", info: Dict[str, Any]) -> Path:
    """The real path of the downloaded file.

    `prepare_filename()` guesses the name; `requested_downloads` is what yt-dlp
    actually wrote — they differ whenever the extension changes.
    """
    downloads = info.get("requested_downloads")
    if downloads and downloads[0].get("filepath"):
        return Path(downloads[0]["filepath"])
    return Path(ydl.prepare_filename(info))


# YouTube intermittently returns 403 on media URLs it signed itself: the same
# call fails and, seconds later, succeeds. Retrying the same URL does not help —
# the whole extraction has to run again to get a freshly signed URL, which is
# why yt-dlp's own `retries` does not cover this case.
#
# The waits are deliberately long. After several downloads in a row YouTube
# starts rate-limiting the IP, and a 2-3 second pause achieves nothing: the
# throttling window needs real time to expire.
DOWNLOAD_RETRY_DELAYS = (5, 20, 45)
DOWNLOAD_ATTEMPTS = len(DOWNLOAD_RETRY_DELAYS) + 1

RETRIABLE_DOWNLOAD_ERRORS = (
    "http error 403", "forbidden", "unable to download video data",
    "requested format is not available", "unable to download webpage",
    "too many requests", "http error 429",
)


def is_retriable_download_error(exc: Exception) -> bool:
    low = str(exc).lower()
    return any(needle in low for needle in RETRIABLE_DOWNLOAD_ERRORS)


def download_media(url: str, temp_dir: Path, hook: Optional[Callable],
                   cancel: threading.Event,
                   on_retry: Optional[Callable[[int, int], None]] = None,
                   ) -> Tuple[Path, Dict[str, Any]]:
    """Download the audio track of `url`, re-extracting on transient failures."""
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            with yt_dlp.YoutubeDL(build_ydl_opts(temp_dir, hook)) as ydl:
                info = ydl.extract_info(url, download=True)
                if not isinstance(info, dict):
                    raise ValueError("yt-dlp returned no metadata for this URL.")
                return downloaded_filepath(ydl, info), info
        except Exception as exc:
            if (cancel.is_set() or attempt == DOWNLOAD_ATTEMPTS
                    or not is_retriable_download_error(exc)):
                raise
            delay = DOWNLOAD_RETRY_DELAYS[attempt - 1]
            if on_retry is not None:
                on_retry(attempt + 1, delay)
            # `cancel.wait` rather than `time.sleep`: during a 45 s pause the
            # Cancel button still has to respond.
            if cancel.wait(delay):
                raise
    raise AssertionError("unreachable: the loop above always returns or raises")


def safe_output_stem(title: str, fallback: str) -> str:
    stem = yt_dlp.utils.sanitize_filename(title or fallback, restricted=False)
    stem = stem.strip().rstrip(".")  # Windows rejects names ending in a dot
    return stem[:120] or fallback


def expand_playlist(url: str) -> List[str]:
    """Resolve a playlist URL into its video URLs, downloading nothing."""
    opts = {**base_ydl_opts(), "extract_flat": "in_playlist", "skip_download": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    # Some playlist-like URLs resolve to nothing; without this guard the caller
    # would surface an opaque AttributeError instead of a usable message.
    if not isinstance(info, dict):
        raise ValueError("This link did not resolve to a readable playlist.")
    urls = []
    for entry in info.get("entries") or []:
        if not entry:
            continue
        target = entry.get("url") or entry.get("webpage_url") or entry.get("id")
        if target and not URL_PATTERN.match(target):
            target = f"https://www.youtube.com/watch?v={target}"
        if target:
            urls.append(target)
    return urls


# --- Settings persistence ----------------------------------------------------

SETTINGS_FILE = Path.home() / ".localscribe.json"
# Preferences written before the project was renamed; read once so an upgrade
# does not silently reset the user's settings.
LEGACY_SETTINGS_FILE = Path.home() / ".transcription_semai.json"


def load_settings() -> Dict[str, Any]:
    for path in (SETTINGS_FILE, LEGACY_SETTINGS_FILE):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
    return {}


def save_settings(data: Dict[str, Any]) -> None:
    try:
        SETTINGS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError:
        pass  # preferences are a nicety; they must never break the app


# --- Task state --------------------------------------------------------------

class Status:
    QUEUED = "queued"
    WORKING = "working"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


# Statuses that mean "this task produced its output; do not redo it".
TERMINAL_SUCCESS = {Status.DONE}


@dataclass
class Task:
    source: Any                 # Path for local files, str for URLs
    display: str
    status: str = Status.QUEUED
    detail: str = "Queued"      # human-readable status shown in the list
    text: str = ""
    # Kept so "Save As…" can still export .srt/.vtt/.json after the batch ends.
    segments: List["Segment"] = field(default_factory=list)
    error: str = ""
    saved: List[Path] = field(default_factory=list)

    @property
    def is_url(self) -> bool:
        return isinstance(self.source, str) and bool(URL_PATTERN.match(self.source))

    @property
    def is_done(self) -> bool:
        return self.status in TERMINAL_SUCCESS


# --- Theme -------------------------------------------------------------------

ctk.set_appearance_mode("system")
ctk.set_default_color_theme("blue")

# Every colour is a (light, dark) pair so both appearance modes stay legible.
COLORS = {
    "bg":            ("#f2f4f7", "#16181d"),
    "surface":       ("#ffffff", "#1e2128"),
    "surface_alt":   ("#f7f8fa", "#24272f"),
    "border":        ("#dfe3e8", "#31353f"),
    "text":          ("#1c2024", "#e8eaed"),
    "text_muted":    ("#5c6470", "#9aa3b0"),
    "accent":        ("#2563eb", "#3b82f6"),
    "accent_hover":  ("#1d4ed8", "#60a5fa"),
    "success":       ("#15803d", "#4ade80"),
    "success_bg":    ("#dcfce7", "#14351f"),
    "warning":       ("#b45309", "#fbbf24"),
    "warning_bg":    ("#fef3c7", "#3a2c0a"),
    "danger":        ("#b91c1c", "#f87171"),
    "danger_bg":     ("#fee2e2", "#3b1414"),
    "info_bg":       ("#dbeafe", "#15294d"),
    "muted_bg":      ("#eef0f3", "#2a2e37"),
}

# Badge styling per task status: (background, foreground).
STATUS_BADGE = {
    Status.QUEUED:    ("muted_bg", "text_muted"),
    Status.WORKING:   ("info_bg", "accent"),
    Status.DONE:      ("success_bg", "success"),
    Status.FAILED:    ("danger_bg", "danger"),
    Status.CANCELLED: ("warning_bg", "warning"),
}


def color(name: str) -> Tuple[str, str]:
    return COLORS[name]


# --- Reusable dialogs --------------------------------------------------------

class ModalDialog(ctk.CTkToplevel):
    """A themed modal dialog, so the app never falls back to native chrome."""

    ICONS = {
        "info": ("ⓘ", "accent"),
        "success": ("✓", "success"),
        "warning": ("⚠", "warning"),
        "error": ("✕", "danger"),
        "question": ("?", "accent"),
    }

    def __init__(self, parent, title: str, message: str, kind: str = "info",
                 buttons: Sequence[str] = ("OK",), destructive: bool = False):
        super().__init__(parent)
        self.result: Optional[str] = None
        self._buttons = list(buttons)

        self.title(title)
        self.configure(fg_color=color("bg"))
        self.resizable(False, False)
        self.transient(parent)

        glyph, tone = self.ICONS.get(kind, self.ICONS["info"])

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=24, pady=(22, 16))

        header = ctk.CTkFrame(body, fg_color="transparent")
        header.pack(fill="x", anchor="w")
        ctk.CTkLabel(header, text=glyph, text_color=color(tone),
                     font=ctk.CTkFont(size=22, weight="bold")).pack(side="left", padx=(0, 12))
        ctk.CTkLabel(header, text=title, text_color=color("text"),
                     font=ctk.CTkFont(size=15, weight="bold")).pack(side="left")

        ctk.CTkLabel(body, text=message, justify="left", anchor="w",
                     wraplength=460, text_color=color("text_muted"),
                     font=ctk.CTkFont(size=12)).pack(fill="x", pady=(14, 0))

        actions = ctk.CTkFrame(self, fg_color="transparent")
        actions.pack(fill="x", padx=24, pady=(0, 20))

        # Rightmost button is the default/confirming action.
        for index, label in enumerate(reversed(self._buttons)):
            is_primary = index == 0
            if is_primary and destructive:
                fg, hover = color("danger"), color("danger")
            elif is_primary:
                fg, hover = color("accent"), color("accent_hover")
            else:
                fg, hover = "transparent", color("muted_bg")
            ctk.CTkButton(
                actions, text=label, width=104, height=34, corner_radius=8,
                fg_color=fg, hover_color=hover,
                text_color="#ffffff" if is_primary else color("text"),
                border_width=0 if is_primary else 1,
                border_color=color("border"),
                font=ctk.CTkFont(size=12, weight="bold" if is_primary else "normal"),
                command=lambda value=label: self._choose(value),
            ).pack(side="right", padx=(8, 0))

        self.protocol("WM_DELETE_WINDOW", lambda: self._choose(self._buttons[0]))
        self.bind("<Escape>", lambda _e: self._choose(self._buttons[0]))
        self.bind("<Return>", lambda _e: self._choose(self._buttons[-1]))

        self._center_on(parent)
        # grab_set() only works once the window is actually mapped.
        self.wait_visibility()
        self.grab_set()
        self.focus_force()

    def _center_on(self, parent) -> None:
        self.update_idletasks()
        width, height = self.winfo_width(), self.winfo_height()
        x = parent.winfo_rootx() + (parent.winfo_width() - width) // 2
        y = parent.winfo_rooty() + (parent.winfo_height() - height) // 3
        self.geometry(f"+{max(x, 0)}+{max(y, 0)}")

    def _choose(self, value: str) -> None:
        self.result = value
        self.grab_release()
        self.destroy()

    @classmethod
    def ask(cls, parent, title: str, message: str, kind: str = "info",
            buttons: Sequence[str] = ("OK",), destructive: bool = False) -> Optional[str]:
        dialog = cls(parent, title, message, kind, buttons, destructive)
        parent.wait_window(dialog)
        return dialog.result


def show_info(parent, title: str, message: str) -> None:
    ModalDialog.ask(parent, title, message, "info")


def show_success(parent, title: str, message: str) -> None:
    ModalDialog.ask(parent, title, message, "success")


def show_warning(parent, title: str, message: str) -> None:
    ModalDialog.ask(parent, title, message, "warning")


def show_error(parent, title: str, message: str) -> None:
    ModalDialog.ask(parent, title, message, "error")


def ask_yes_no(parent, title: str, message: str, yes: str = "Yes", no: str = "No",
               destructive: bool = False) -> bool:
    return ModalDialog.ask(parent, title, message, "question",
                           buttons=(no, yes), destructive=destructive) == yes


class FormDialog(ctk.CTkToplevel):
    """A themed modal dialog with one or more text fields (optionally masked)."""

    _center_on = ModalDialog._center_on

    def __init__(self, parent, title: str, message: str,
                 fields: Sequence[Tuple[str, bool]], ok: str = "OK"):
        super().__init__(parent)
        self.values: Optional[List[str]] = None
        self._entries: List[ctk.CTkEntry] = []

        self.title(title)
        self.configure(fg_color=color("bg"))
        self.resizable(False, False)
        self.transient(parent)

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=24, pady=(22, 10))
        ctk.CTkLabel(body, text=title, anchor="w", text_color=color("text"),
                     font=ctk.CTkFont(size=15, weight="bold")).pack(fill="x")
        ctk.CTkLabel(body, text=message, justify="left", anchor="w", wraplength=440,
                     text_color=color("text_muted"),
                     font=ctk.CTkFont(size=12)).pack(fill="x", pady=(10, 8))
        for label, secret in fields:
            ctk.CTkLabel(body, text=label, anchor="w", text_color=color("text_muted"),
                         font=ctk.CTkFont(size=11)).pack(fill="x", pady=(6, 2))
            entry = ctk.CTkEntry(body, height=34, corner_radius=8, width=440,
                                 show="•" if secret else "", font=ctk.CTkFont(size=12),
                                 fg_color=color("surface_alt"), border_color=color("border"),
                                 text_color=color("text"))
            entry.pack(fill="x")
            self._entries.append(entry)

        actions = ctk.CTkFrame(self, fg_color="transparent")
        actions.pack(fill="x", padx=24, pady=(10, 20))
        ctk.CTkButton(actions, text=ok, width=104, height=34, corner_radius=8,
                      fg_color=color("accent"), hover_color=color("accent_hover"),
                      text_color="#ffffff", font=ctk.CTkFont(size=12, weight="bold"),
                      command=self._submit).pack(side="right", padx=(8, 0))
        ctk.CTkButton(actions, text="Cancel", width=104, height=34, corner_radius=8,
                      fg_color="transparent", hover_color=color("muted_bg"),
                      text_color=color("text"), border_width=1, border_color=color("border"),
                      font=ctk.CTkFont(size=12), command=self._cancel).pack(side="right")

        self.protocol("WM_DELETE_WINDOW", self._cancel)
        self.bind("<Escape>", lambda _e: self._cancel())
        self.bind("<Return>", lambda _e: self._submit())
        self._center_on(parent)
        self.wait_visibility()
        self.grab_set()
        self._entries[0].focus_force()

    def _submit(self) -> None:
        self.values = [entry.get() for entry in self._entries]
        self.grab_release()
        self.destroy()

    def _cancel(self) -> None:
        self.values = None
        self.grab_release()
        self.destroy()

    @classmethod
    def ask(cls, parent, title: str, message: str, fields: Sequence[Tuple[str, bool]],
            ok: str = "OK") -> Optional[List[str]]:
        """The entered values, or None if the user cancelled or left a field empty."""
        dialog = cls(parent, title, message, fields, ok)
        parent.wait_window(dialog)
        if dialog.values is None or not all(v.strip() for v in dialog.values):
            return None
        return dialog.values


# --- Task list row -----------------------------------------------------------

class TaskRow(ctk.CTkFrame):
    """One row of the source list: label, status badge and a remove button."""

    def __init__(self, parent, task_id: str, task: Task,
                 on_remove: Callable[[str], None],
                 on_select: Callable[[str], None]):
        super().__init__(parent, fg_color=color("surface"), corner_radius=8,
                         border_width=1, border_color=color("border"))
        self.task_id = task_id
        self._on_select = on_select
        self._selected = False

        self.grid_columnconfigure(1, weight=1)

        icon = "🔗" if task.is_url else "🎞"
        self.icon_label = ctk.CTkLabel(self, text=icon, width=26,
                                       font=ctk.CTkFont(size=13))
        self.icon_label.grid(row=0, column=0, padx=(10, 4), pady=9)

        self.name_label = ctk.CTkLabel(self, text=self._elide(task.display), anchor="w",
                                       text_color=color("text"),
                                       font=ctk.CTkFont(size=12))
        self.name_label.grid(row=0, column=1, sticky="ew", padx=(2, 10), pady=9)

        self.badge = ctk.CTkLabel(self, text=task.detail, corner_radius=6,
                                  width=118, height=23,
                                  font=ctk.CTkFont(size=11, weight="bold"))
        self.badge.grid(row=0, column=2, padx=(0, 8), pady=9)

        self.remove_button = ctk.CTkButton(
            self, text="✕", width=26, height=26, corner_radius=6,
            fg_color="transparent", hover_color=color("danger_bg"),
            text_color=color("text_muted"), font=ctk.CTkFont(size=13),
            command=lambda: on_remove(task_id))
        self.remove_button.grid(row=0, column=3, padx=(0, 8), pady=9)

        self.set_status(task)
        # Children swallow clicks, so every one of them has to forward the event.
        for widget in (self, self.icon_label, self.name_label, self.badge):
            widget.bind("<Button-1>", self._clicked)

    @staticmethod
    def _elide(text: str, limit: int = 78) -> str:
        return text if len(text) <= limit else text[:limit - 1] + "…"

    def _clicked(self, _event) -> None:
        self._on_select(self.task_id)

    def set_status(self, task: Task) -> None:
        bg_key, fg_key = STATUS_BADGE.get(task.status, STATUS_BADGE[Status.QUEUED])
        self.badge.configure(text=self._elide(task.detail, 22),
                             fg_color=color(bg_key), text_color=color(fg_key))

    def set_selected(self, selected: bool) -> None:
        self._selected = selected
        self.configure(border_color=color("accent") if selected else color("border"),
                       border_width=2 if selected else 1)

    def set_enabled(self, enabled: bool) -> None:
        self.remove_button.configure(state="normal" if enabled else "disabled")


# --- Application -------------------------------------------------------------

# --- Telegram group picker ---------------------------------------------------

GROUPS_CACHE = Path.home() / ".localscribe_telegram_groups.json"


def plain_text(text: str) -> str:
    """Lowercase, accent-insensitive; 'fancy' Unicode lettering folds to plain letters."""
    folded = unicodedata.normalize("NFKD", text)
    return "".join(c for c in folded if not unicodedata.combining(c)).casefold()


def load_groups_cache() -> List[Dict[str, Any]]:
    try:
        data = json.loads(GROUPS_CACHE.read_text(encoding="utf-8"))
        return [g for g in data if isinstance(g, dict) and "id" in g and "title" in g]
    except (OSError, ValueError, TypeError):
        return []


def save_groups_cache(groups: List[Dict[str, Any]]) -> None:
    clean = [{k: v for k, v in g.items() if not k.startswith("_")} for g in groups]
    try:
        GROUPS_CACHE.write_text(json.dumps(clean, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass  # a cache is a nicety


class GroupPicker(ctk.CTkToplevel):
    """A searchable, filterable list of the user's Telegram groups and channels.

    Hundreds of chats do not fit in a dropdown, so this is a window of its own. The list is
    a plain tk.Listbox on purpose: CTk widgets are too slow to rebuild for every keystroke.
    """

    COUNT_LIMIT = 80          # most groups counted per click (one request each)
    TYPES = {"All": None, "Groups": "group", "Channels": "channel"}
    SORTS = ("Name (A–Z)", "Most videos")

    def __init__(self, parent, groups: List[Dict[str, Any]], on_select: Callable,
                 on_refresh: Callable, on_count: Callable, on_close: Callable):
        super().__init__(parent)
        self.groups = groups
        self.visible: List[Dict[str, Any]] = []
        self._on_select, self._on_refresh = on_select, on_refresh
        self._on_count, self._on_close = on_count, on_close

        self.title("Choose a Telegram group")
        self.configure(fg_color=color("bg"))
        self.geometry("880x680")
        self.minsize(720, 520)
        self.transient(parent)

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=20, pady=(18, 6))
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(3, weight=1)

        head = ctk.CTkFrame(body, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew")
        ctk.CTkLabel(head, text="Your groups and channels", text_color=color("text"),
                     font=ctk.CTkFont(size=15, weight="bold")).pack(side="left")
        self.count_label = ctk.CTkLabel(head, text="", text_color=color("text_muted"),
                                        font=ctk.CTkFont(size=12, weight="bold"))
        self.count_label.pack(side="right", padx=(14, 0))
        self.refresh_button = self._small_button(head, "Refresh", self._on_refresh)
        self.refresh_button.configure(width=80)
        self.refresh_button.pack(side="right", padx=(8, 0))
        self.count_button = self._small_button(head, "Count videos", self._count_visible)
        self.count_button.configure(width=200)  # longest label: “Narrow to ≤80 to count”
        self.count_button.pack(side="right")

        self.search_entry = ctk.CTkEntry(
            body, height=38, corner_radius=8, font=ctk.CTkFont(size=13),
            placeholder_text="Search by name — several words narrow it down",
            fg_color=color("surface"), border_color=color("border"), text_color=color("text"))
        self.search_entry.grid(row=1, column=0, sticky="ew", pady=(10, 8))

        filters = ctk.CTkFrame(body, fg_color="transparent")
        filters.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        self.type_var = tk.StringVar(value="All")
        self.sort_var = tk.StringVar(value=self.SORTS[0])
        self.hide_var = tk.BooleanVar(value=True)
        self.topics_var = tk.BooleanVar(value=False)
        for variable, values, width in ((self.type_var, list(self.TYPES), 110),
                                        (self.sort_var, list(self.SORTS), 150)):
            ctk.CTkOptionMenu(
                filters, variable=variable, values=values, width=width, height=30,
                corner_radius=8, font=ctk.CTkFont(size=12), fg_color=color("surface"),
                button_color=color("border"), button_hover_color=color("muted_bg"),
                text_color=color("text"), dropdown_fg_color=color("surface"),
                dropdown_text_color=color("text"),
                command=lambda _v: self._apply()).pack(side="left", padx=(0, 10))
        for text, variable in (("Hide saving-restricted", self.hide_var),
                               ("Topics only", self.topics_var)):
            ctk.CTkSwitch(
                filters, text=text, variable=variable, command=self._apply,
                font=ctk.CTkFont(size=12), text_color=color("text"),
                progress_color=color("accent"), button_color="#ffffff",
                fg_color=color("muted_bg"), switch_width=36, switch_height=18
            ).pack(side="left", padx=(0, 14))

        frame = ctk.CTkFrame(body, fg_color=color("surface"), corner_radius=8,
                             border_width=1, border_color=color("border"))
        frame.grid(row=3, column=0, sticky="nsew")
        frame.grid_columnconfigure(0, weight=1)
        frame.grid_rowconfigure(0, weight=1)
        mode = 1 if ctk.get_appearance_mode().lower() == "dark" else 0
        self._muted = color("text_muted")[mode]
        self.listbox = tk.Listbox(
            frame, activestyle="none", exportselection=False, borderwidth=0,
            highlightthickness=0, relief="flat", font=ctk.CTkFont(size=13),
            background=color("surface")[mode], foreground=color("text")[mode],
            selectbackground=color("accent")[mode], selectforeground="#ffffff")
        self.listbox.grid(row=0, column=0, sticky="nsew", padx=(8, 0), pady=6)
        scroll = ctk.CTkScrollbar(frame, command=self.listbox.yview)
        scroll.grid(row=0, column=1, sticky="ns", padx=(0, 4), pady=6)
        self.listbox.configure(yscrollcommand=scroll.set)

        self.detail_label = ctk.CTkLabel(
            body, text="", anchor="w", justify="left", wraplength=800,
            text_color=color("text_muted"), font=ctk.CTkFont(size=12))
        self.detail_label.grid(row=4, column=0, sticky="ew", pady=(8, 0))

        actions = ctk.CTkFrame(self, fg_color="transparent")
        actions.pack(fill="x", padx=20, pady=(6, 18))
        self.select_button = ctk.CTkButton(
            actions, text="Select group", width=130, height=36, corner_radius=8,
            fg_color=color("accent"), hover_color=color("accent_hover"), text_color="#ffffff",
            font=ctk.CTkFont(size=12, weight="bold"), command=self._choose)
        self.select_button.pack(side="right")
        ctk.CTkButton(
            actions, text="Cancel", width=100, height=36, corner_radius=8,
            fg_color="transparent", hover_color=color("muted_bg"), text_color=color("text"),
            border_width=1, border_color=color("border"), font=ctk.CTkFont(size=12),
            command=self.close).pack(side="right", padx=(0, 8))

        self.search_entry.bind("<KeyRelease>", lambda _e: self._apply())
        self.search_entry.bind("<Down>", lambda _e: self._focus_list())
        self.search_entry.bind("<Return>", lambda _e: self._choose())
        self.listbox.bind("<<ListboxSelect>>", lambda _e: self._show_detail())
        self.listbox.bind("<Double-Button-1>", lambda _e: self._choose())
        self.listbox.bind("<Return>", lambda _e: self._choose())
        self.bind("<Escape>", lambda _e: self.close())
        self.protocol("WM_DELETE_WINDOW", self.close)

        self._center_on(parent)
        self._apply()
        self.after(150, self.search_entry.focus_set)

    _center_on = ModalDialog._center_on

    @staticmethod
    def _small_button(parent, text: str, command: Callable) -> ctk.CTkButton:
        return ctk.CTkButton(
            parent, text=text, command=command, height=30, corner_radius=8,
            fg_color="transparent", border_width=1, border_color=color("border"),
            text_color=color("text"), hover_color=color("muted_bg"),
            font=ctk.CTkFont(size=12))

    # -- data ----------------------------------------------------------------

    def set_groups(self, groups: List[Dict[str, Any]]) -> None:
        self.groups = groups
        self._apply()

    @staticmethod
    def _row_text(group: Dict[str, Any]) -> str:
        parts = ["channel" if group.get("kind") == "channel" else "group"]
        if group.get("forum"):
            parts.append("topics")
        if group.get("protected"):
            parts.append("saving restricted")
        videos = group.get("videos")
        if isinstance(videos, int):
            parts.append(f"{videos:,} videos")
        return f"{group['title']}    ·    {' · '.join(parts)}"

    def _filtered(self) -> List[Dict[str, Any]]:
        tokens = plain_text(self.search_entry.get()).split()
        kind = self.TYPES[self.type_var.get()]
        rows = []
        for group in self.groups:
            if "_plain" not in group:
                group["_plain"] = plain_text(group["title"])
            if tokens and not all(token in group["_plain"] for token in tokens):
                continue
            if kind and group.get("kind", "group") != kind:
                continue
            if self.hide_var.get() and group.get("protected"):
                continue
            if self.topics_var.get() and not group.get("forum"):
                continue
            rows.append(group)
        if self.sort_var.get() == self.SORTS[1]:
            rows.sort(key=lambda g: (-(g["videos"] if isinstance(g.get("videos"), int) else -1),
                                     g["_plain"]))
        else:
            rows.sort(key=lambda g: g["_plain"])
        return rows

    def _apply(self) -> None:
        previous = self.selected()
        self.visible = self._filtered()
        self.listbox.delete(0, "end")
        for index, group in enumerate(self.visible):
            self.listbox.insert("end", self._row_text(group))
            if group.get("protected"):
                self.listbox.itemconfig(index, foreground=self._muted)
        self.count_label.configure(text=f"{len(self.visible)} of {len(self.groups)}")

        if self.visible:
            keep = next((i for i, g in enumerate(self.visible)
                         if previous is not None and g["id"] == previous["id"]), 0)
            self.listbox.selection_set(keep)
            self.listbox.see(keep)
        self.select_button.configure(state="normal" if self.visible else "disabled")
        self._show_detail()
        self._update_count_button()

    def _update_count_button(self) -> None:
        todo = [g for g in self.visible
                if not isinstance(g.get("videos"), int) and not g.get("protected")]
        if not self.visible or not todo:
            self.count_button.configure(
                text="Videos counted" if self.visible else "Count videos", state="disabled")
        elif len(todo) > self.COUNT_LIMIT:
            self.count_button.configure(
                text=f"Narrow to ≤{self.COUNT_LIMIT} to count", state="disabled")
        else:
            self.count_button.configure(text=f"Count videos ({len(todo)})", state="normal")

    def selected(self) -> Optional[Dict[str, Any]]:
        chosen = self.listbox.curselection()
        if not chosen or chosen[0] >= len(self.visible):
            return None
        return self.visible[chosen[0]]

    def _show_detail(self) -> None:
        group = self.selected()
        if group is None:
            self.detail_label.configure(text="No group matches the search and filters.")
            return
        text = f"{group['title']}   (id {group['id']})"
        if group.get("protected"):
            text += "\n⚠  Saving is restricted here: nothing can be downloaded or transcribed."
        elif isinstance(group.get("audios"), int) and group.get("audios"):
            text += f"\n{group.get('videos', 0):,} videos and {group['audios']:,} audio files."
        self.detail_label.configure(text=text)

    # -- actions -------------------------------------------------------------

    def _focus_list(self) -> str:
        self.listbox.focus_set()
        return "break"

    def _count_visible(self) -> None:
        todo = [g["id"] for g in self.visible
                if not isinstance(g.get("videos"), int) and not g.get("protected")]
        if todo and len(todo) <= self.COUNT_LIMIT:
            self._on_count(todo)

    def _choose(self) -> None:
        group = self.selected()
        if group is None:
            return
        self._on_select(group)
        self.close()

    def close(self) -> None:
        self._on_close()
        self.destroy()


class DnDCTk(ctk.CTk, TkinterDnD.DnDWrapper):
    """CustomTkinter root with tkinterdnd2 drag-and-drop support bolted on."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.TkdndVersion = TkinterDnD._require(self)


class LocalScribeApp:
    LANGUAGES = {
        "Auto-detect": None, "English": "en", "Portuguese": "pt", "Spanish": "es",
        "French": "fr", "German": "de", "Italian": "it", "Japanese": "ja",
        "Chinese": "zh", "Russian": "ru", "Korean": "ko", "Arabic": "ar",
        "Dutch": "nl", "Polish": "pl", "Turkish": "tr",
    }

    MEDIA_EXTENSIONS = ("*.mp3 *.mp4 *.m4a *.wav *.avi *.mkv *.mov *.flac "
                        "*.ogg *.opus *.webm *.aac *.wma")

    def __init__(self, root: DnDCTk):
        self.root = root
        self.root.title("LocalScribe")
        self.root.geometry("1120x860")
        self.root.minsize(960, 720)
        self.root.configure(fg_color=color("bg"))

        self.settings = load_settings()
        ctk.set_appearance_mode(self.settings.get("appearance", "system"))

        # Hardware and runtime probing both shell out to external binaries, so
        # they run off the main thread; the window must not wait on them.
        self.device_info = DeviceInfo(problem="detecting...")
        self.js_runtime = JsRuntimeStatus()
        self.probe_complete = False

        self.backend: Any = FasterWhisperBackend()
        self.output_directory = Path(self.settings.get("output_dir", ""))
        self.event_queue: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
        self.tasks: Dict[str, Task] = {}
        self.rows: Dict[str, TaskRow] = {}
        self.task_order: List[str] = []
        self.task_counter = 0
        self.selected_task: Optional[str] = None
        self.is_processing = False
        self.is_expanding = False
        self.cancel_event = threading.Event()
        self.ffmpeg_path = Path()

        # Course (Panda Video) and Telegram modes.
        self.mode = "files"
        self.mode_frames: Dict[str, ctk.CTkFrame] = {}
        self.mode_options: Dict[str, Dict[str, Any]] = {}
        self.mode_controls: List[Any] = []       # widgets locked while a batch runs
        self.precision_menus: List[ctk.CTkOptionMenu] = []
        self.estimate_labels: List[ctk.CTkLabel] = []
        self.batch_stats = {"done": 0, "total": 0}
        self.course_modules: List[Dict[str, Any]] = []
        self.course_module_vars: List[tk.BooleanVar] = []
        self.course_count_labels: List[ctk.CTkLabel] = []
        self.course_boxes: List[ctk.CTkCheckBox] = []
        self.course_progress: List[Tuple[int, str, int, int]] = []
        self.tg_groups_data: List[Dict[str, Any]] = load_groups_cache()
        self.tg_selected: Dict[str, str] = {"text": self.settings.get("tg_group", ""),
                                            "id": self.settings.get("tg_group_id", "")}
        self.group_picker: Optional[GroupPicker] = None
        self.transcription_cards: Dict[str, ctk.CTkFrame] = {}
        self.goal_cards: Dict[str, Tuple[ctk.CTkFrame, ctk.CTkLabel, ctk.CTkLabel]] = {}
        self.tg_manifest: Optional[Dict[str, Any]] = None
        self.telegram_checked = False

        self._setup_ffmpeg_environment()
        self._build_ui()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(80, self._pump_events)
        threading.Thread(target=self._probe_environment, daemon=True).start()

    # -- environment probing -------------------------------------------------

    def _probe_environment(self) -> None:
        """Detect GPU and JS runtime off the main thread (both spawn processes)."""
        device = detect_device()
        runtime = detect_js_runtime()
        self.event_queue.put(("probe_done", (device, runtime)))

    def _on_probe_done(self, payload: Tuple[DeviceInfo, JsRuntimeStatus]) -> None:
        self.device_info, self.js_runtime = payload
        self.probe_complete = True

        is_cuda = self.device_info.is_cuda
        self.device_badge.configure(
            text=f"{'⚡' if is_cuda else '🖥'}  {self.device_info.describe()}",
            fg_color=color("success_bg" if is_cuda else "warning_bg"),
            text_color=color("success" if is_cuda else "warning"))
        if is_cuda:
            self.gpu_help_button.pack_forget()
        else:
            self.gpu_help_button.pack(side="left", padx=(0, 8),
                                      before=self.appearance_button)

        allowed = CUDA_COMPUTE_TYPES if is_cuda else CPU_COMPUTE_TYPES
        for menu in self.precision_menus:  # one per mode; they share a variable
            menu.configure(values=[AUTO_PRECISION] + allowed)
        if self.precision_var.get() not in [AUTO_PRECISION] + allowed:
            self.precision_var.set(AUTO_PRECISION)

        if self.js_runtime.ok:
            self.runtime_badge.configure(
                text=f"JS: {self.js_runtime.name}",
                fg_color=color("success_bg"), text_color=color("success"))
        else:
            self.runtime_badge.configure(
                text="JS runtime missing",
                fg_color=color("warning_bg"), text_color=color("warning"))

        self.start_button.configure(state="normal")
        self._set_status("Ready")
        self._refresh_estimate()

    # -- UI construction -----------------------------------------------------

    def _build_ui(self) -> None:
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        self._build_header()

        self.body = ctk.CTkFrame(self.root, fg_color="transparent")
        self.body.grid(row=1, column=0, sticky="nsew", padx=20, pady=(4, 0))
        self.body.grid_rowconfigure(0, weight=1)
        self.body.grid_columnconfigure(0, weight=1)

        self._build_main_view()
        self._build_results_view()
        self._build_footer()
        self.show_main_view()
        self._set_mode(self.settings.get("mode", "files"))

    def _build_header(self) -> None:
        header = ctk.CTkFrame(self.root, fg_color=color("surface"), corner_radius=0,
                              height=64)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_propagate(False)
        header.grid_columnconfigure(1, weight=1)

        title = ctk.CTkFrame(header, fg_color="transparent")
        title.grid(row=0, column=0, sticky="w", padx=(20, 0), pady=12)
        ctk.CTkLabel(title, text="🎙", font=ctk.CTkFont(size=22)).pack(side="left",
                                                                      padx=(0, 10))
        text_block = ctk.CTkFrame(title, fg_color="transparent")
        text_block.pack(side="left")
        ctk.CTkLabel(text_block, text="LocalScribe", anchor="w",
                     text_color=color("text"),
                     font=ctk.CTkFont(size=16, weight="bold")).pack(anchor="w")
        ctk.CTkLabel(text_block, text="Local speech-to-text — transcription never leaves your machine",
                     anchor="w", text_color=color("text_muted"),
                     font=ctk.CTkFont(size=11)).pack(anchor="w")

        badges = ctk.CTkFrame(header, fg_color="transparent")
        badges.grid(row=0, column=2, sticky="e", padx=(0, 16), pady=12)

        self.runtime_badge = ctk.CTkLabel(
            badges, text="checking…", corner_radius=6, height=26, width=104,
            fg_color=color("muted_bg"), text_color=color("text_muted"),
            font=ctk.CTkFont(size=11, weight="bold"))
        self.runtime_badge.pack(side="left", padx=(0, 8))
        self.runtime_badge.bind("<Button-1>", lambda _e: self._show_runtime_help())

        self.device_badge = ctk.CTkLabel(
            badges, text="🔎  Detecting hardware…", corner_radius=6, height=26,
            fg_color=color("muted_bg"), text_color=color("text_muted"),
            font=ctk.CTkFont(size=11, weight="bold"))
        self.device_badge.pack(side="left", padx=(0, 8))

        self.gpu_help_button = ctk.CTkButton(
            badges, text="Why no GPU?", width=96, height=26, corner_radius=6,
            fg_color="transparent", border_width=1, border_color=color("border"),
            text_color=color("text"), hover_color=color("muted_bg"),
            font=ctk.CTkFont(size=11), command=self._show_gpu_help)
        # Only shown once probing proves the GPU is unusable.
        self.gpu_help_button.pack_forget()

        self.appearance_button = ctk.CTkButton(
            badges, text="◐", width=32, height=26, corner_radius=6,
            fg_color="transparent", border_width=1, border_color=color("border"),
            text_color=color("text"), hover_color=color("muted_bg"),
            font=ctk.CTkFont(size=13), command=self._toggle_appearance)
        self.appearance_button.pack(side="left")

    def _card(self, parent, title: str, subtitle: str = "") -> ctk.CTkFrame:
        card = ctk.CTkFrame(parent, fg_color=color("surface"), corner_radius=12,
                            border_width=1, border_color=color("border"))
        head = ctk.CTkFrame(card, fg_color="transparent")
        head.pack(fill="x", padx=16, pady=(13, 0))
        ctk.CTkLabel(head, text=title, anchor="w", text_color=color("text"),
                     font=ctk.CTkFont(size=13, weight="bold")).pack(side="left")
        if subtitle:
            ctk.CTkLabel(head, text=subtitle, anchor="w",
                         text_color=color("text_muted"),
                         font=ctk.CTkFont(size=11)).pack(side="left", padx=(10, 0))
        return card

    def _build_main_view(self) -> None:
        self.main_view = ctk.CTkScrollableFrame(self.body, fg_color="transparent")
        self.main_view.grid(row=0, column=0, sticky="nsew")
        self.main_view.grid_columnconfigure(0, weight=1)

        self._build_mode_bar(self.main_view).grid(row=0, column=0, sticky="w", pady=(8, 0))
        container = ctk.CTkFrame(self.main_view, fg_color="transparent")
        container.grid(row=1, column=0, sticky="ew")
        container.grid_columnconfigure(0, weight=1)
        for key, _label in self.MODES:
            frame = ctk.CTkFrame(container, fg_color="transparent")
            frame.grid(row=0, column=0, sticky="ew")
            frame.grid_columnconfigure(0, weight=1)
            self.mode_frames[key] = frame
        self.files_frame = self.mode_frames["files"]

        self._build_sources_card()
        self._build_settings_card()
        self._build_output_card()
        self._build_course_frame()
        self._build_telegram_frame()

    def _build_sources_card(self) -> None:
        card = self._card(self.files_frame, "Sources",
                          "drag files anywhere onto this list")
        card.grid(row=0, column=0, sticky="ew", pady=(8, 12))
        card.grid_columnconfigure(0, weight=1)

        toolbar = ctk.CTkFrame(card, fg_color="transparent")
        toolbar.pack(fill="x", padx=16, pady=(10, 8))

        self.add_files_button = self._button(toolbar, "＋  Add Files",
                                             self._browse_files, primary=True)
        self.add_files_button.pack(side="left")
        self.add_urls_button = self._button(toolbar, "🔗  Add URLs", self._add_urls_dialog)
        self.add_urls_button.pack(side="left", padx=8)
        self.clear_done_button = self._button(toolbar, "Clear Completed",
                                              self._clear_completed)
        self.clear_done_button.pack(side="right")
        self.clear_button = self._button(toolbar, "Clear All", self._clear_all)
        self.clear_button.pack(side="right", padx=8)

        self.task_list = ctk.CTkScrollableFrame(
            card, fg_color=color("surface_alt"), corner_radius=8, height=228)
        self.task_list.pack(fill="both", expand=True, padx=16, pady=(0, 14))
        self.task_list.grid_columnconfigure(0, weight=1)

        self.empty_label = ctk.CTkLabel(
            self.task_list,
            text="\n\nNo sources yet\n\nDrop media files here, or use the buttons above.\n",
            text_color=color("text_muted"), font=ctk.CTkFont(size=12))
        self.empty_label.grid(row=0, column=0, pady=26)

        # Drop targets must be registered on the concrete tk widgets.
        for widget in (self.task_list, self.empty_label):
            widget.drop_target_register("DND_Files")
            widget.dnd_bind("<<Drop>>", self._handle_drop)

    def _build_settings_card(self) -> None:
        card = self._card(self.files_frame, "Settings")
        card.grid(row=1, column=0, sticky="ew", pady=(0, 12))

        grid = ctk.CTkFrame(card, fg_color="transparent")
        grid.pack(fill="x", padx=16, pady=(10, 14))
        for col in (1, 3):
            grid.grid_columnconfigure(col, weight=1)

        # Row 0 — model and precision
        self._field_label(grid, "Model", 0, 0)
        self.model_var = tk.StringVar(value=self.settings.get("model", DEFAULT_MODEL))
        self.model_menu = ctk.CTkOptionMenu(
            grid, variable=self.model_var, values=list(MODELS), width=180, height=32,
            corner_radius=8, font=ctk.CTkFont(size=12),
            fg_color=color("surface_alt"), button_color=color("border"),
            button_hover_color=color("muted_bg"), text_color=color("text"),
            dropdown_fg_color=color("surface"), dropdown_text_color=color("text"),
            command=lambda _v: self._refresh_estimate())
        self.model_menu.grid(row=0, column=1, sticky="w", padx=(0, 22), pady=6)

        self._field_label(grid, "Precision", 0, 2)
        self.precision_var = tk.StringVar(
            value=self.settings.get("compute_type", AUTO_PRECISION))
        self.precision_menu = ctk.CTkOptionMenu(
            grid, variable=self.precision_var, values=[AUTO_PRECISION], width=160,
            height=32, corner_radius=8, font=ctk.CTkFont(size=12),
            fg_color=color("surface_alt"), button_color=color("border"),
            button_hover_color=color("muted_bg"), text_color=color("text"),
            dropdown_fg_color=color("surface"), dropdown_text_color=color("text"),
            command=lambda _v: self._refresh_estimate())
        self.precision_menu.grid(row=0, column=3, sticky="w", pady=6)
        self.precision_menus.append(self.precision_menu)

        self.estimate_label = ctk.CTkLabel(grid, text="", anchor="w",
                                           text_color=color("text_muted"),
                                           font=ctk.CTkFont(size=11, weight="bold"))
        self.estimate_label.grid(row=0, column=4, sticky="w", padx=(18, 0), pady=6)
        self.estimate_labels.append(self.estimate_label)

        # Row 1 — language and backend
        self._field_label(grid, "Language", 1, 0)
        self.language_var = tk.StringVar(
            value=self.settings.get("language", "Auto-detect"))
        if self.language_var.get() not in self.LANGUAGES:
            self.language_var.set("Auto-detect")
        self.language_menu = ctk.CTkOptionMenu(
            grid, variable=self.language_var, values=list(self.LANGUAGES), width=180,
            height=32, corner_radius=8, font=ctk.CTkFont(size=12),
            fg_color=color("surface_alt"), button_color=color("border"),
            button_hover_color=color("muted_bg"), text_color=color("text"),
            dropdown_fg_color=color("surface"), dropdown_text_color=color("text"))
        self.language_menu.grid(row=1, column=1, sticky="w", padx=(0, 22), pady=6)

        self._field_label(grid, "Backend", 1, 2)
        backends = [FasterWhisperBackend.name]
        if OpenAIWhisperBackend.available():
            backends.append(OpenAIWhisperBackend.name)
        self.backend_var = tk.StringVar(value=FasterWhisperBackend.name)
        self.backend_menu = ctk.CTkOptionMenu(
            grid, variable=self.backend_var, values=backends, width=160, height=32,
            corner_radius=8, font=ctk.CTkFont(size=12),
            fg_color=color("surface_alt"), button_color=color("border"),
            button_hover_color=color("muted_bg"), text_color=color("text"),
            dropdown_fg_color=color("surface"), dropdown_text_color=color("text"),
            command=lambda _v: self._refresh_estimate())
        self.backend_menu.grid(row=1, column=3, sticky="w", pady=6)

        # Row 2 — toggles
        toggles = ctk.CTkFrame(grid, fg_color="transparent")
        toggles.grid(row=2, column=0, columnspan=5, sticky="w", pady=(10, 2))

        self.translate_var = tk.BooleanVar(value=False)
        self.translate_switch = self._switch(toggles, "Translate to English",
                                             self.translate_var)
        self.translate_switch.pack(side="left", padx=(0, 26))

        self.vad_var = tk.BooleanVar(value=self.settings.get("vad", True))
        self.vad_switch = self._switch(toggles, "Voice filter (skip silence)",
                                       self.vad_var)
        self.vad_switch.pack(side="left")

        # Row 3 — output formats
        formats_row = ctk.CTkFrame(grid, fg_color="transparent")
        formats_row.grid(row=3, column=0, columnspan=5, sticky="w", pady=(12, 0))
        ctk.CTkLabel(formats_row, text="Save as", text_color=color("text_muted"),
                     font=ctk.CTkFont(size=12)).pack(side="left", padx=(0, 14))

        self.format_vars: Dict[str, tk.BooleanVar] = {}
        self.format_boxes: List[ctk.CTkCheckBox] = []
        saved_formats = self.settings.get("formats", ["txt"])
        for fmt in WRITERS:
            var = tk.BooleanVar(value=fmt in saved_formats)
            self.format_vars[fmt] = var
            box = ctk.CTkCheckBox(
                formats_row, text=f".{fmt}", variable=var, width=64, checkbox_width=18,
                checkbox_height=18, corner_radius=5, border_width=2,
                font=ctk.CTkFont(size=12), text_color=color("text"),
                fg_color=color("accent"), hover_color=color("accent_hover"),
                border_color=color("border"))
            box.pack(side="left", padx=(0, 10))
            self.format_boxes.append(box)

    def _build_output_card(self) -> None:
        card = self._card(self.files_frame, "Output folder",
                          "required for batches and URLs")
        card.grid(row=2, column=0, sticky="ew", pady=(0, 14))

        row = ctk.CTkFrame(card, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(10, 14))

        self.output_var = tk.StringVar(
            value=str(self.output_directory) if self.output_directory.is_dir()
            else "No folder selected")
        self.output_entry = ctk.CTkEntry(
            row, textvariable=self.output_var, height=34, corner_radius=8,
            font=ctk.CTkFont(size=12), fg_color=color("surface_alt"),
            border_color=color("border"), text_color=color("text_muted"))
        self.output_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.output_entry.configure(state="readonly")

        self.browse_button = self._button(row, "Browse…", self._select_output_directory)
        self.browse_button.pack(side="left")
        self.open_folder_button = self._button(row, "Open", self._open_output_dir)
        self.open_folder_button.pack(side="left", padx=(8, 0))

    def _build_results_view(self) -> None:
        self.results_view = ctk.CTkFrame(self.body, fg_color="transparent")
        self.results_view.grid_rowconfigure(1, weight=1)
        self.results_view.grid_columnconfigure(1, weight=1)

        toolbar = ctk.CTkFrame(self.results_view, fg_color="transparent")
        toolbar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(8, 10))
        self._button(toolbar, "←  Back", self.show_main_view).pack(side="left")
        self._button(toolbar, "Copy", self._copy_to_clipboard).pack(side="right")
        self._button(toolbar, "Save As…", self._save_current).pack(side="right", padx=8)
        self._button(toolbar, "Open Folder", self._open_output_dir).pack(side="right")

        self.result_list = ctk.CTkScrollableFrame(
            self.results_view, fg_color=color("surface"), corner_radius=12,
            border_width=1, border_color=color("border"), width=290)
        self.result_list.grid(row=1, column=0, sticky="nsw", pady=(0, 14))
        self.result_list.grid_columnconfigure(0, weight=1)

        detail = ctk.CTkFrame(self.results_view, fg_color=color("surface"),
                              corner_radius=12, border_width=1,
                              border_color=color("border"))
        detail.grid(row=1, column=1, sticky="nsew", padx=(12, 0), pady=(0, 14))
        detail.grid_rowconfigure(1, weight=1)
        detail.grid_columnconfigure(0, weight=1)

        self.result_title = ctk.CTkLabel(detail, text="", anchor="w",
                                         text_color=color("text"),
                                         font=ctk.CTkFont(size=13, weight="bold"))
        self.result_title.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 6))

        self.result_text = ctk.CTkTextbox(
            detail, corner_radius=8, wrap="word", font=ctk.CTkFont(size=13),
            fg_color=color("surface_alt"), text_color=color("text"),
            border_width=1, border_color=color("border"))
        self.result_text.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 16))
        self.result_text.configure(state="disabled")

        self.result_rows: Dict[str, TaskRow] = {}

    def _build_footer(self) -> None:
        footer = ctk.CTkFrame(self.root, fg_color=color("surface"), corner_radius=0,
                              height=76)
        footer.grid(row=2, column=0, sticky="ew")
        footer.grid_propagate(False)
        footer.grid_columnconfigure(0, weight=1)

        left = ctk.CTkFrame(footer, fg_color="transparent")
        left.grid(row=0, column=0, sticky="ew", padx=20, pady=14)
        left.grid_columnconfigure(0, weight=1)

        self.status_label = ctk.CTkLabel(left, text="Detecting hardware…", anchor="w",
                                         text_color=color("text_muted"),
                                         font=ctk.CTkFont(size=12))
        self.status_label.grid(row=0, column=0, sticky="ew")

        bars = ctk.CTkFrame(left, fg_color="transparent")
        bars.grid(row=1, column=0, sticky="ew", pady=(8, 0))

        ctk.CTkLabel(bars, text="Current", text_color=color("text_muted"),
                     font=ctk.CTkFont(size=10)).pack(side="left", padx=(0, 6))
        self.task_bar = ctk.CTkProgressBar(bars, width=190, height=7, corner_radius=4,
                                           progress_color=color("accent"),
                                           fg_color=color("muted_bg"))
        self.task_bar.pack(side="left", padx=(0, 18))
        self.task_bar.set(0)

        ctk.CTkLabel(bars, text="Overall", text_color=color("text_muted"),
                     font=ctk.CTkFont(size=10)).pack(side="left", padx=(0, 6))
        self.total_bar = ctk.CTkProgressBar(bars, width=190, height=7, corner_radius=4,
                                            progress_color=color("success"),
                                            fg_color=color("muted_bg"))
        self.total_bar.pack(side="left")
        self.total_bar.set(0)

        actions = ctk.CTkFrame(footer, fg_color="transparent")
        actions.grid(row=0, column=1, sticky="e", padx=(0, 20), pady=14)

        self.cancel_button = ctk.CTkButton(
            actions, text="Cancel", width=100, height=42, corner_radius=9,
            fg_color="transparent", border_width=1, border_color=color("border"),
            text_color=color("text"), hover_color=color("danger_bg"),
            font=ctk.CTkFont(size=12), state="disabled",
            command=self._cancel_processing)
        self.cancel_button.pack(side="left", padx=(0, 10))

        self.start_button = ctk.CTkButton(
            actions, text="Transcribe", width=176, height=42, corner_radius=9,
            fg_color=color("accent"), hover_color=color("accent_hover"),
            text_color="#ffffff", font=ctk.CTkFont(size=14, weight="bold"),
            state="disabled", command=self._start_processing)
        self.start_button.pack(side="left")

    # -- small widget factories ----------------------------------------------

    def _button(self, parent, text: str, command: Callable,
                primary: bool = False) -> ctk.CTkButton:
        if primary:
            return ctk.CTkButton(
                parent, text=text, command=command, height=32, corner_radius=8,
                fg_color=color("accent"), hover_color=color("accent_hover"),
                text_color="#ffffff", font=ctk.CTkFont(size=12, weight="bold"))
        return ctk.CTkButton(
            parent, text=text, command=command, height=32, corner_radius=8,
            fg_color="transparent", border_width=1, border_color=color("border"),
            text_color=color("text"), hover_color=color("muted_bg"),
            font=ctk.CTkFont(size=12))

    def _switch(self, parent, text: str, variable: tk.BooleanVar) -> ctk.CTkSwitch:
        return ctk.CTkSwitch(
            parent, text=text, variable=variable, font=ctk.CTkFont(size=12),
            text_color=color("text"), progress_color=color("accent"),
            button_color="#ffffff", fg_color=color("muted_bg"),
            switch_width=40, switch_height=20)

    def _field_label(self, parent, text: str, row: int, column: int) -> None:
        ctk.CTkLabel(parent, text=text, anchor="w", text_color=color("text_muted"),
                     font=ctk.CTkFont(size=12)).grid(
            row=row, column=column, sticky="w", padx=(0, 12), pady=6)

    # -- navigation ----------------------------------------------------------

    def show_main_view(self) -> None:
        self.results_view.grid_remove()
        self.main_view.grid(row=0, column=0, sticky="nsew")

    def show_results_view(self) -> None:
        self.main_view.grid_remove()
        self.results_view.grid(row=0, column=0, sticky="nsew")

    def _toggle_appearance(self) -> None:
        current = ctk.get_appearance_mode()
        new_mode = "light" if current.lower() == "dark" else "dark"
        ctk.set_appearance_mode(new_mode)
        self.settings["appearance"] = new_mode

    def _show_gpu_help(self) -> None:
        show_info(self.root, "GPU acceleration",
                  f"Reason: {self.device_info.problem or 'unknown'}\n\n"
                  "Requirements for GPU acceleration:\n\n"
                  "    1. An NVIDIA card with an up-to-date driver.\n"
                  "    2. The CUDA libraries, installable via pip:\n\n"
                  "        pip install nvidia-cublas-cu12 nvidia-cudnn-cu12\n\n"
                  "Neither the CUDA Toolkit nor PyTorch is required.")

    def _show_runtime_help(self) -> None:
        if self.js_runtime.ok:
            show_success(self.root, "JavaScript runtime",
                         f"Using '{self.js_runtime.name}'. YouTube downloads are "
                         "fully supported.")
            return
        show_warning(self.root, "JavaScript runtime missing",
                     f"{self.js_runtime.problem}\n\n{JS_RUNTIME_HELP}")

    # -- source list ---------------------------------------------------------

    def _add_tasks(self, sources: List[Any]) -> None:
        added = 0
        existing = {str(task.source) for task in self.tasks.values()}
        for source in sources:
            if str(source) in existing:
                continue  # silently skip exact duplicates
            existing.add(str(source))
            self.task_counter += 1
            task_id = f"task_{self.task_counter}"
            display = source.name if isinstance(source, Path) else str(source)
            task = Task(source=source, display=display)
            self.tasks[task_id] = task
            self.task_order.append(task_id)
            row = TaskRow(self.task_list, task_id, task, self._remove_task,
                          self._select_task)
            self.rows[task_id] = row
            added += 1
        self._relayout_task_list()
        if added:
            self._set_status(f"{added} source(s) added — {len(self.tasks)} in the list.")

    def _relayout_task_list(self) -> None:
        self.empty_label.grid_remove()
        for index, task_id in enumerate(self.task_order):
            self.rows[task_id].grid(row=index, column=0, sticky="ew", padx=8,
                                    pady=(6 if index == 0 else 3, 3))
        if not self.task_order:
            self.empty_label.grid(row=0, column=0, pady=26)

    def _remove_task(self, task_id: str) -> None:
        if self.is_processing:
            return
        row = self.rows.pop(task_id, None)
        if row is not None:
            row.destroy()
        self.tasks.pop(task_id, None)
        if task_id in self.task_order:
            self.task_order.remove(task_id)
        if self.selected_task == task_id:
            self.selected_task = None
        self._relayout_task_list()

    def _select_task(self, task_id: str) -> None:
        self.selected_task = task_id
        for tid, row in self.rows.items():
            row.set_selected(tid == task_id)

    def _clear_all(self) -> None:
        if self.is_processing:
            return
        for row in self.rows.values():
            row.destroy()
        self.rows.clear()
        self.tasks.clear()
        self.task_order.clear()
        self.selected_task = None
        self.task_counter = 0
        self._relayout_task_list()
        self._set_status("List cleared.")

    def _clear_completed(self) -> None:
        if self.is_processing:
            return
        done = [tid for tid in self.task_order if self.tasks[tid].is_done]
        for task_id in done:
            self._remove_task(task_id)
        self._set_status(f"{len(done)} completed source(s) removed."
                         if done else "No completed sources to remove.")

    def _handle_drop(self, event) -> None:
        raw = event.data
        paths = re.findall(r"\{([^}]+)\}", raw) if "{" in raw else raw.split()
        if paths:
            self._add_tasks([Path(p) for p in paths])

    def _browse_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Select media files",
            filetypes=(("Supported media", self.MEDIA_EXTENSIONS), ("All files", "*.*")))
        if paths:
            self._add_tasks([Path(p) for p in paths])

    def _add_urls_dialog(self) -> None:
        dialog = ctk.CTkToplevel(self.root)
        dialog.title("Add URLs")
        dialog.geometry("600x400")
        dialog.configure(fg_color=color("bg"))
        dialog.transient(self.root)

        ctk.CTkLabel(dialog, text="Add URLs", anchor="w", text_color=color("text"),
                     font=ctk.CTkFont(size=15, weight="bold")).pack(
            fill="x", padx=24, pady=(20, 2))
        ctk.CTkLabel(dialog, text="One per line. Any site yt-dlp supports works, "
                                  "not just YouTube.", anchor="w",
                     text_color=color("text_muted"),
                     font=ctk.CTkFont(size=11)).pack(fill="x", padx=24, pady=(0, 12))

        box = ctk.CTkTextbox(dialog, corner_radius=8, font=ctk.CTkFont(size=12),
                             fg_color=color("surface"), text_color=color("text"),
                             border_width=1, border_color=color("border"))
        box.pack(fill="both", expand=True, padx=24)
        box.focus_set()

        actions = ctk.CTkFrame(dialog, fg_color="transparent")
        actions.pack(fill="x", padx=24, pady=16)

        def on_add() -> None:
            lines = [u.strip() for u in box.get("1.0", "end").splitlines() if u.strip()]
            dialog.grab_release()
            dialog.destroy()
            valid = [u for u in lines if URL_PATTERN.match(u)]
            invalid = [u for u in lines if not URL_PATTERN.match(u)]
            if invalid:
                show_warning(self.root, "Some lines were ignored",
                             "These lines do not look like URLs:\n\n"
                             + "\n".join(f"    • {u}" for u in invalid[:10]))
            if not valid:
                return
            self._maybe_expand_playlists(valid)

        def on_cancel() -> None:
            dialog.grab_release()
            dialog.destroy()

        self._button(actions, "Cancel", on_cancel).pack(side="right")
        self._button(actions, "Add to List", on_add, primary=True).pack(
            side="right", padx=8)
        dialog.protocol("WM_DELETE_WINDOW", on_cancel)
        dialog.bind("<Escape>", lambda _e: on_cancel())

        dialog.wait_visibility()
        dialog.grab_set()

    def _maybe_expand_playlists(self, urls: List[str]) -> None:
        playlists = [u for u in urls if is_expandable_playlist(u)]
        if not playlists:
            self._add_tasks(urls)
            return
        expand = ask_yes_no(
            self.root, "Link points into a playlist",
            f"{len(playlists)} of {len(urls)} link(s) point to a video that sits "
            "inside a playlist.\n\n"
            "ADD ALL — queue every video in those playlists. That can be dozens "
            "of videos, each producing its own transcript.\n\n"
            "JUST THIS — queue only the linked video and ignore the rest of the "
            "playlist.\n\nWhen in doubt, choose JUST THIS.",
            yes="Add All", no="Just This")
        if not expand:
            self._add_tasks(urls)
            return
        # Reading playlists hits the network, so it runs off the main thread.
        # Controls stay locked until it finishes — otherwise the user could start
        # a batch that silently excludes the videos still being resolved.
        self.is_expanding = True
        self._set_controls_enabled(False)
        self._set_status("Reading playlist(s)…")
        threading.Thread(target=self._expand_playlists_task,
                         args=(urls, playlists), daemon=True).start()

    def _expand_playlists_task(self, all_urls: List[str], playlists: List[str]) -> None:
        resolved: List[str] = []
        for url in all_urls:
            if url not in playlists:
                resolved.append(url)
                continue
            try:
                resolved.extend(expand_playlist(url) or [url])
            except Exception as exc:
                self.event_queue.put(
                    ("status", f"Could not read playlist: {friendly_download_error(exc)}"))
                resolved.append(url)
        self.event_queue.put(("expand_done", resolved))

    # -- output folder -------------------------------------------------------

    def _select_output_directory(self) -> None:
        path = filedialog.askdirectory(title="Select the output folder")
        if path:
            self.output_directory = Path(path)
            self.output_var.set(str(self.output_directory))

    def _open_output_dir(self) -> None:
        if not self.output_directory.is_dir():
            show_info(self.root, "No folder", "No output folder has been selected yet.")
            return
        if sys.platform == "win32":
            os.startfile(self.output_directory)  # noqa: S606 - Windows explorer
        else:
            opener = "xdg-open" if sys.platform.startswith("linux") else "open"
            subprocess.Popen([opener, str(self.output_directory)])

    # -- VRAM estimate -------------------------------------------------------

    def _effective_compute_type(self) -> str:
        chosen = self.precision_var.get()
        if chosen != AUTO_PRECISION:
            return chosen
        return auto_compute_type(self.model_var.get(), self.device_info)

    def _set_estimate(self, text: str, tone: str) -> None:
        for label in self.estimate_labels:  # one per mode
            label.configure(text=text, text_color=color(tone))

    def _refresh_estimate(self) -> None:
        if not self.probe_complete:
            return
        # The course and Telegram modes always use faster-whisper, whatever the
        # backend picked for files, so the legacy warning only applies in that mode.
        if self.mode == "files" and self.backend_var.get() != FasterWhisperBackend.name:
            self._set_estimate("openai-whisper uses ~2x more memory", "warning")
            return
        compute = self._effective_compute_type()
        if not self.device_info.is_cuda:
            self._set_estimate(f"CPU · {compute}", "text_muted")
            return
        needed = vram_estimate_mb(self.model_var.get(), compute)
        if not self.device_info.vram_known:
            self._set_estimate(f"~{needed} MiB · free VRAM unknown", "warning")
            return
        budget = self.device_info.usable_vram_mb
        if needed > budget:
            self._set_estimate(f"⚠  ~{needed} MiB > {budget} MiB free ({compute})", "danger")
        else:
            self._set_estimate(f"✓  ~{needed} MiB VRAM ({compute})", "success")

    # -- processing ----------------------------------------------------------

    def _selected_formats(self) -> List[str]:
        return [fmt for fmt, var in self.format_vars.items() if var.get()]

    def _start_processing(self) -> None:
        if self.is_processing or self.is_expanding:
            return
        if self.mode == "course":
            self._start_course()
            return
        if self.mode == "telegram":
            self._start_telegram()
            return

        # Only tasks that have not already produced output are re-run. Without
        # this, going Back from the results view and pressing Transcribe again
        # re-downloads and re-transcribes everything that already succeeded.
        pending = [tid for tid in self.task_order if not self.tasks[tid].is_done]
        if not self.task_order:
            show_warning(self.root, "Nothing to do",
                         "Add media files or URLs to the source list first.")
            return
        if not pending:
            show_info(self.root, "Everything is done",
                      "Every source in the list has already been transcribed.\n\n"
                      "Use 'Clear Completed' to start a new batch.")
            return
        if not self._selected_formats():
            show_warning(self.root, "No output format",
                         "Select at least one output format (.txt, .srt, .vtt, .json).")
            return

        tasks = [self.tasks[tid] for tid in pending]
        needs_folder = len(tasks) > 1 or any(task.is_url for task in tasks)
        if needs_folder and not self.output_directory.is_dir():
            show_error(self.root, "Output folder required",
                       "Processing multiple sources or URLs writes each transcript "
                       "to disk, so an output folder must be selected.")
            return

        if any(task.is_url for task in tasks) and not self.js_runtime.ok:
            if not ask_yes_no(
                self.root, "JavaScript runtime missing",
                f"{self.js_runtime.problem}\n\n{JS_RUNTIME_HELP}\n\n"
                "URL downloads will most likely fail. Continue anyway?",
                yes="Continue", no="Go Back"):
                return

        # The legacy backend shells out to the FFmpeg binary; faster-whisper does not.
        if self.backend_var.get() == OpenAIWhisperBackend.name and not self.ffmpeg_path.is_file():
            show_error(self.root, "FFmpeg required",
                       "The 'openai-whisper' backend needs FFmpeg installed and on "
                       "the PATH.\n\nUse the default 'faster-whisper' backend, which "
                       "decodes through PyAV and needs no FFmpeg.")
            return

        if self.backend_var.get() == FasterWhisperBackend.name and not self._vram_ok():
            return

        self._persist_settings()
        self.is_processing = True
        self.cancel_event.clear()
        self._set_controls_enabled(False)
        self.cancel_button.configure(state="normal")
        self.total_bar.set(0)
        self.task_bar.set(0)
        threading.Thread(target=self._process_batch, args=(pending,), daemon=True).start()

    def _cancel_processing(self) -> None:
        if self.is_processing:
            self.cancel_event.set()
            self.cancel_button.configure(state="disabled")
            self._set_status("Cancelling — the current task will stop shortly…")

    def _process_batch(self, task_ids: List[str]) -> None:
        temp_root = Path(tempfile.gettempdir()) / "localscribe"
        temp_root.mkdir(parents=True, exist_ok=True)
        try:
            # Only build a backend when the selection actually changed; the old
            # code allocated one on every run purely to compare its type.
            wanted = self.backend_var.get()
            if wanted != self.backend.name:
                self.backend.unload()
                self.backend = BACKENDS[wanted]()

            model_name = self.model_var.get()
            compute_type = self._effective_compute_type()
            language = self.LANGUAGES[self.language_var.get()]
            task_type = "translate" if self.translate_var.get() else "transcribe"
            use_vad = self.vad_var.get()
            formats = self._selected_formats()
            save_to_disk = self.output_directory.is_dir()

            self.event_queue.put(("status", f"Loading model '{model_name}' "
                                            f"({self.device_info.device}/{compute_type})…"))
            self.backend.load(model_name, self.device_info.device, compute_type)

            claimed: set = set()  # output paths already taken by this batch
            total = len(task_ids)
            for index, task_id in enumerate(task_ids):
                if self.cancel_event.is_set():
                    self._mark_remaining_cancelled(task_ids[index:])
                    break
                self.event_queue.put(("total_progress", index / total))
                self.event_queue.put(("task_progress", 0.0))
                try:
                    self._process_one(task_id, self.tasks[task_id], temp_root, language,
                                      task_type, use_vad, formats, save_to_disk, claimed)
                except Cancelled:
                    self._mark_remaining_cancelled(task_ids[index:])
                    break

            self.event_queue.put(("total_progress", 1.0))
            self.event_queue.put(("results_ready", None))
        except Exception as exc:
            self.event_queue.put(("error", f"Batch processing failed: {exc}"))
            traceback.print_exc()
        finally:
            self.event_queue.put(("finish", None))

    def _process_one(self, task_id: str, task: Task, temp_root: Path,
                     language: Optional[str], task_type: str, use_vad: bool,
                     formats: List[str], save_to_disk: bool, claimed: set) -> None:
        # Each URL task downloads into its own directory, which is removed whole
        # afterwards. yt-dlp leaves .part and fragment files behind on a failed
        # or cancelled download, and those are not covered by deleting only the
        # final file — which is all the previous version tracked.
        work_dir: Optional[Path] = None
        media_path: Optional[Path] = None
        output_stem = Path(str(task.source)).stem

        try:
            if task.is_url:
                work_dir = temp_root / task_id
                work_dir.mkdir(parents=True, exist_ok=True)
                self._update_task(task_id, Status.WORKING, "Downloading…")
                try:
                    media_path, info = download_media(
                        task.source, work_dir, self._download_hook, self.cancel_event,
                        lambda n, wait: self._update_task(
                            task_id, Status.WORKING,
                            f"Retry {n}/{DOWNLOAD_ATTEMPTS} in {wait}s"),
                    )
                    output_stem = safe_output_stem(info.get("title", ""), media_path.stem)
                except Exception as exc:
                    # The progress hook raises Cancelled, which yt-dlp re-wraps.
                    if self.cancel_event.is_set():
                        raise Cancelled() from exc
                    self._fail_task(task_id, task, "Download failed",
                                    friendly_download_error(exc))
                    return
            else:
                media_path = Path(task.source)
                if not media_path.is_file():
                    self._fail_task(task_id, task, "File not found",
                                    f"The file '{media_path}' does not exist.")
                    return

            try:
                self._update_task(task_id, Status.WORKING, "Transcribing…")
                result = self.backend.transcribe(
                    media_path, language, task_type, use_vad,
                    lambda pct: self.event_queue.put(("task_progress", pct / 100.0)),
                    self.cancel_event,
                )
                task.text = result.text
                task.segments = result.segments
                if save_to_disk:
                    task.saved = self._write_outputs(output_stem, result, formats, claimed)
                    detail = "Saved · " + ", ".join(f".{f}" for f in formats)
                else:
                    detail = "Transcribed"
                self._update_task(task_id, Status.DONE, detail)
            except Cancelled:
                self._update_task(task_id, Status.CANCELLED, "Cancelled")
                raise
            except Exception as exc:
                self._fail_task(task_id, task, "Transcription failed", str(exc))
                traceback.print_exc()
        finally:
            if work_dir is not None:
                shutil.rmtree(work_dir, ignore_errors=True)

    def _write_outputs(self, stem: str, result: TranscriptionResult,
                       formats: List[str], claimed: set) -> List[Path]:
        """Write every requested format, never clobbering an existing file.

        Two sources can easily share a title — think a playlist with repeated
        episode names, or identically named files from different folders. The
        suffix is resolved once for the whole set so a task's .txt and .srt keep
        matching names.
        """
        stem = self._unique_stem(stem, formats, claimed)
        written: List[Path] = []
        for fmt in formats:
            path = self.output_directory / f"{stem}.{fmt}"
            path.write_text(WRITERS[fmt](result.segments, result.text), encoding="utf-8")
            claimed.add(path)
            written.append(path)
        return written

    def _unique_stem(self, stem: str, formats: List[str], claimed: set) -> str:
        counter = 1
        candidate = stem
        while True:
            paths = [self.output_directory / f"{candidate}.{fmt}" for fmt in formats]
            if not any(p.exists() or p in claimed for p in paths):
                return candidate
            counter += 1
            candidate = f"{stem} ({counter})"

    def _update_task(self, task_id: str, status: str, detail: str) -> None:
        task = self.tasks.get(task_id)
        if task is not None:
            task.status = status
            task.detail = detail
        self.event_queue.put(("task_status", task_id))

    def _fail_task(self, task_id: str, task: Task, detail: str, error: str) -> None:
        task.error = error
        self._update_task(task_id, Status.FAILED, detail)

    def _mark_remaining_cancelled(self, task_ids: List[str]) -> None:
        for task_id in task_ids:
            task = self.tasks.get(task_id)
            if task is not None and task.status in (Status.QUEUED, Status.WORKING):
                self._update_task(task_id, Status.CANCELLED, "Cancelled")

    def _download_hook(self, data: Dict[str, Any]) -> None:
        if self.cancel_event.is_set():
            raise Cancelled()
        if data.get("status") == "downloading":
            total = data.get("total_bytes") or data.get("total_bytes_estimate")
            if total:
                fraction = data.get("downloaded_bytes", 0) / total
                self.event_queue.put(("task_progress", min(fraction, 1.0)))

    # -- event pump ----------------------------------------------------------

    def _pump_events(self) -> None:
        try:
            while not self.event_queue.empty():
                message, payload = self.event_queue.get_nowait()
                self._handle_event(message, payload)
        finally:
            self.root.after(80, self._pump_events)

    def _handle_event(self, message: str, payload: Any) -> None:
        if message == "status":
            self._set_status(payload)
        elif message == "task_progress":
            self.task_bar.set(max(0.0, min(float(payload), 1.0)))
        elif message == "total_progress":
            self.total_bar.set(max(0.0, min(float(payload), 1.0)))
        elif message == "task_status":
            row, task = self.rows.get(payload), self.tasks.get(payload)
            if row is not None and task is not None:
                row.set_status(task)
                self._set_status(f"{task.display[:60]} — {task.detail}")
        elif message == "probe_done":
            self._on_probe_done(payload)
        elif message == "expand_done":
            self.is_expanding = False
            self._set_controls_enabled(True)
            self._add_tasks(payload)
        elif message == "results_ready":
            self._show_results()
        elif message == "batch_event":
            self._on_batch_event(*payload)
        elif message == "batch_summary":
            self._on_batch_summary(payload)
        elif message == "async_done":
            on_done, button, result = payload
            self._enable_button(button)
            on_done(result)
        elif message == "async_error":
            button, detail = payload
            self._enable_button(button)
            self._set_status("Ready")
            show_error(self.root, "Telegram", detail)
        elif message == "ask_input":
            title, prompt, fields, box, done = payload
            box["value"] = FormDialog.ask(self.root, title, prompt, fields)
            done.set()
        elif message == "error":
            self._handle_error(payload)
        elif message == "finish":
            self.is_processing = False
            self._set_controls_enabled(True)
            self.cancel_button.configure(state="disabled")
            self.task_bar.set(0)
            self._set_status("Batch cancelled." if self.cancel_event.is_set()
                             else "Batch complete.")

    def _set_controls_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        widgets = [self.add_files_button, self.add_urls_button, self.clear_button,
                   self.clear_done_button, self.model_menu, self.precision_menu,
                   self.language_menu, self.backend_menu, self.translate_switch,
                   self.vad_switch, self.browse_button, self.start_button,
                   *self.format_boxes, *self.mode_controls, *self.course_boxes,
                   *self.mode_buttons.values()]
        for widget in widgets:
            try:
                widget.configure(state=state)
            except (tk.TclError, ValueError):
                pass
        for row in self.rows.values():
            row.set_enabled(enabled)

    # -- results -------------------------------------------------------------

    def _show_results(self) -> None:
        for row in self.result_rows.values():
            row.destroy()
        self.result_rows.clear()

        for index, task_id in enumerate(self.task_order):
            task = self.tasks[task_id]
            row = TaskRow(self.result_list, task_id, task,
                          on_remove=lambda _tid: None, on_select=self._render_result)
            row.remove_button.grid_remove()
            row.grid(row=index, column=0, sticky="ew", padx=8,
                     pady=(6 if index == 0 else 3, 3))
            self.result_rows[task_id] = row

        if self.task_order:
            self._render_result(self.task_order[0])
        self.show_results_view()

    def _render_result(self, task_id: str) -> None:
        task = self.tasks.get(task_id)
        if task is None:
            return
        for tid, row in self.result_rows.items():
            row.set_selected(tid == task_id)

        self.result_title.configure(text=task.display)
        body = [f"Status: {task.detail}"]
        if task.saved:
            body.append("Saved: " + ", ".join(p.name for p in task.saved))
        body.append("")
        body.append(task.error if task.error else (task.text or "(no text produced)"))

        self.result_text.configure(state="normal")
        self.result_text.delete("1.0", "end")
        self.result_text.insert("1.0", "\n".join(body))
        self.result_text.configure(state="disabled")
        self.selected_task = task_id

    def _save_current(self) -> None:
        task = self.tasks.get(self.selected_task) if self.selected_task else None
        if task is None or not task.text:
            show_warning(self.root, "Nothing to save",
                         "Select a completed transcription first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".txt", initialfile=f"{Path(task.display).stem}.txt",
            filetypes=[("Text", "*.txt"), ("SubRip subtitle", "*.srt"),
                       ("WebVTT subtitle", "*.vtt"), ("JSON", "*.json"),
                       ("All files", "*.*")],
            title="Save transcription")
        if not path:
            return
        try:
            suffix = Path(path).suffix.lstrip(".").lower()
            writer = WRITERS.get(suffix, to_txt)
            Path(path).write_text(writer(task.segments, task.text), encoding="utf-8")
            self._set_status(f"Saved to {path}")
        except OSError as exc:
            show_error(self.root, "Could not save", str(exc))

    def _copy_to_clipboard(self) -> None:
        task = self.tasks.get(self.selected_task) if self.selected_task else None
        content = task.text if task and task.text else self.result_text.get("1.0", "end")
        self.root.clipboard_clear()
        self.root.clipboard_append(content.strip())
        self._set_status("Copied to clipboard.")

    # -- helpers -------------------------------------------------------------

    def _handle_error(self, message: str) -> None:
        self.is_processing = False
        self.total_bar.set(0)
        self.task_bar.set(0)
        self._set_status("An error occurred.")
        self._set_controls_enabled(True)
        show_error(self.root, "Error", str(message))

    def _set_status(self, message: str) -> None:
        self.status_label.configure(text=message)

    def _persist_settings(self) -> None:
        self.settings.update({
            "model": self.model_var.get(),
            "compute_type": self.precision_var.get(),
            "language": self.language_var.get(),
            "vad": self.vad_var.get(),
            "formats": self._selected_formats(),
            "output_dir": str(self.output_directory) if self.output_directory.is_dir() else "",
            "appearance": ctk.get_appearance_mode().lower(),
            "mode": self.mode,
            "course_manifest": str(self.course_manifest_path) if self.course_modules else "",
            "course_referer": self.course_referer_var.get(),
            "course_out": self.course_out_var.get(),
            "tg_group": self.tg_group_var.get(),
            "tg_group_id": self.tg_selected["id"],
            "tg_topic": self.tg_topic_var.get(),
            "tg_since": self.tg_since_var.get(),
            "tg_until": self.tg_until_var.get(),
            "tg_documents": self.tg_documents_var.get(),
            "tg_out": self.tg_out_var.get(),
            "tg_videos": self.tg_videos_var.get(),
            "tg_goal": self.tg_goal_var.get(),
        })
        # Never persist API keys or sessions here: those live in .env / telegram.session.
        for mode in ("course", "telegram"):
            options = self.mode_options[mode]
            self.settings.update({
                f"{mode}_language": options["language"].get(),
                f"{mode}_timestamps": options["timestamps"].get(),
                f"{mode}_prompt": options["prompt"].get("1.0", "end").strip(),
                f"{mode}_hotwords": options["hotwords"].get().strip(),
            })
        save_settings(self.settings)

    def _on_close(self) -> None:
        if self.is_processing and not ask_yes_no(
            self.root, "Transcription in progress",
            "A batch is still running. Quit anyway?",
            yes="Quit", no="Stay", destructive=True,
        ):
            return
        self.cancel_event.set()
        self._persist_settings()
        self.backend.unload()
        self.root.destroy()

    # -- extra modes: course (Panda Video) and Telegram ----------------------
    #
    # Both reuse the model, precision and device selection of the main settings.
    # The heavy lifting lives in course_transcribe.py / telegram_transcribe.py,
    # which are also command-line tools; this section is only the front end.

    MODES = (("files", "Files & URLs"), ("course", "Course"), ("telegram", "Telegram"))
    MANIFEST_SCRIPT = Path(__file__).resolve().parent / "course_manifest.js"
    PROJECT_DIR = Path(__file__).resolve().parent

    def _option_menu(self, parent, variable: tk.StringVar, values: List[str],
                     width: int = 180, command: Optional[Callable] = None) -> ctk.CTkOptionMenu:
        return ctk.CTkOptionMenu(
            parent, variable=variable, values=values, width=width, height=32,
            corner_radius=8, font=ctk.CTkFont(size=12), fg_color=color("surface_alt"),
            button_color=color("border"), button_hover_color=color("muted_bg"),
            text_color=color("text"), dropdown_fg_color=color("surface"),
            dropdown_text_color=color("text"), command=command)

    def _entry(self, parent, variable: Optional[tk.StringVar] = None, width: int = 0,
               readonly: bool = False) -> ctk.CTkEntry:
        options: Dict[str, Any] = {"width": width} if width else {}
        entry = ctk.CTkEntry(parent, textvariable=variable, height=34, corner_radius=8,
                             font=ctk.CTkFont(size=12), fg_color=color("surface_alt"),
                             border_color=color("border"), text_color=color("text"),
                             **options)
        if readonly:
            entry.configure(state="readonly", text_color=color("text_muted"))
        return entry

    def _hint(self, parent, text: str) -> ctk.CTkLabel:
        return ctk.CTkLabel(parent, text=text, justify="left", anchor="w", wraplength=880,
                            text_color=color("text_muted"), font=ctk.CTkFont(size=11))

    def _folder_row(self, parent, variable: tk.StringVar, browse: Callable,
                    open_folder: Callable) -> Tuple[ctk.CTkFrame, List[ctk.CTkButton]]:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        self._entry(row, variable, readonly=True).pack(side="left", fill="x",
                                                       expand=True, padx=(0, 10))
        browse_button = self._button(row, "Browse…", browse)
        browse_button.pack(side="left")
        open_button = self._button(row, "Open", open_folder)
        open_button.pack(side="left", padx=(8, 0))
        return row, [browse_button, open_button]

    def _build_mode_bar(self, parent) -> ctk.CTkFrame:
        bar = ctk.CTkFrame(parent, fg_color="transparent")
        self.mode_buttons: Dict[str, ctk.CTkButton] = {}
        for key, label in self.MODES:
            button = self._button(bar, label, lambda k=key: self._set_mode(k))
            button.configure(width=130)
            button.pack(side="left", padx=(0, 8))
            self.mode_buttons[key] = button
        return bar

    def _set_mode(self, mode: str) -> None:
        if self.is_processing or mode not in self.mode_frames:
            return
        self.mode = mode
        for key, button in self.mode_buttons.items():
            selected = key == mode
            button.configure(
                fg_color=color("accent") if selected else "transparent",
                hover_color=color("accent_hover") if selected else color("muted_bg"),
                text_color="#ffffff" if selected else color("text"),
                border_width=0 if selected else 1,
                font=ctk.CTkFont(size=12, weight="bold" if selected else "normal"))
        for key, frame in self.mode_frames.items():
            if key == mode:
                frame.grid()
            else:
                frame.grid_remove()
        self._refresh_estimate()
        self._sync_start_label()
        if mode == "telegram" and not self.telegram_checked:
            self.telegram_checked = True
            self._refresh_telegram_account()

    def _build_transcription_card(self, parent, mode: str, row: int,
                                  default_language: str, default_prompt: str,
                                  default_hotwords: str) -> None:
        """Model/precision are shared with the main settings; the rest is per mode."""
        card = self._card(parent, "Transcription",
                          "the model and precision are shared with the other modes")
        card.grid(row=row, column=0, sticky="ew", pady=(0, 12))
        self.transcription_cards[mode] = card
        grid = ctk.CTkFrame(card, fg_color="transparent")
        grid.pack(fill="x", padx=16, pady=(10, 14))
        grid.grid_columnconfigure(1, weight=1)
        grid.grid_columnconfigure(3, weight=1)

        self._field_label(grid, "Model", 0, 0)
        model_menu = self._option_menu(grid, self.model_var, list(MODELS),
                                       command=lambda _v: self._refresh_estimate())
        model_menu.grid(row=0, column=1, sticky="w", padx=(0, 22), pady=6)
        self._field_label(grid, "Precision", 0, 2)
        precision_menu = self._option_menu(grid, self.precision_var,
                                           [AUTO_PRECISION],
                                           width=160,
                                           command=lambda _v: self._refresh_estimate())
        precision_menu.grid(row=0, column=3, sticky="w", pady=6)
        estimate = ctk.CTkLabel(grid, text="", anchor="w", text_color=color("text_muted"),
                                font=ctk.CTkFont(size=11, weight="bold"))
        estimate.grid(row=0, column=4, sticky="w", padx=(18, 0), pady=6)
        self.precision_menus.append(precision_menu)
        self.estimate_labels.append(estimate)

        self._field_label(grid, "Language", 1, 0)
        language_var = tk.StringVar(value=self.settings.get(f"{mode}_language", default_language))
        if language_var.get() not in self.LANGUAGES:
            language_var.set(default_language)
        language_menu = self._option_menu(grid, language_var, list(self.LANGUAGES))
        language_menu.grid(row=1, column=1, sticky="w", padx=(0, 22), pady=6)
        timestamps_var = tk.BooleanVar(value=self.settings.get(f"{mode}_timestamps", True))
        timestamps_switch = self._switch(grid, "Timestamps [hh:mm:ss]", timestamps_var)
        timestamps_switch.grid(row=1, column=2, columnspan=3, sticky="w", pady=6)

        self._field_label(grid, "Prompt", 2, 0)
        prompt_box = ctk.CTkTextbox(
            grid, height=74, corner_radius=8, wrap="word", font=ctk.CTkFont(size=12),
            fg_color=color("surface_alt"), text_color=color("text"),
            border_width=1, border_color=color("border"))
        prompt_box.grid(row=2, column=1, columnspan=4, sticky="ew", pady=6)
        prompt_box.insert("1.0", self.settings.get(f"{mode}_prompt", default_prompt))

        self._field_label(grid, "Hotwords", 3, 0)
        hotwords_var = tk.StringVar(value=self.settings.get(f"{mode}_hotwords", default_hotwords))
        self._entry(grid, hotwords_var).grid(row=3, column=1, columnspan=4, sticky="ew", pady=6)
        self._hint(grid, "Prompt: vocabulary and style of the content. Hotwords: terms Whisper "
                         "should prefer when unsure (use sparingly).").grid(
            row=4, column=1, columnspan=4, sticky="w")

        self.mode_options[mode] = {
            "language": language_var, "timestamps": timestamps_var,
            "prompt": prompt_box, "hotwords": hotwords_var}
        self.mode_controls += [model_menu, precision_menu, language_menu,
                               timestamps_switch, prompt_box]

    def _transcription_options(self, mode: str) -> Dict[str, Any]:
        options = self.mode_options[mode]
        return {"language": self.LANGUAGES[options["language"].get()],
                "language_name": options["language"].get(),
                "timestamps": options["timestamps"].get(),
                "prompt": options["prompt"].get("1.0", "end").strip(),
                "hotwords": options["hotwords"].get().strip(),
                "model_name": self.model_var.get(),
                "compute": self._effective_compute_type()}

    def _vram_ok(self) -> bool:
        """Warn before a model that will not fit in VRAM spills into system memory."""
        if not (self.device_info.is_cuda and self.device_info.vram_known):
            return True
        compute = self._effective_compute_type()
        needed = vram_estimate_mb(self.model_var.get(), compute)
        budget = self.device_info.usable_vram_mb
        if needed <= budget:
            return True
        return ask_yes_no(
            self.root, "Not enough VRAM",
            f"Model '{self.model_var.get()}' at {compute} needs about "
            f"{needed} MiB, but only ~{budget} MiB are free.\n\n"
            "Transcription will spill into system memory and become VERY slow.\n\n"
            "Suggestion: use 'large-v3-turbo' with 'int8_float16' precision.\n\n"
            "Continue anyway?",
            yes="Continue", no="Go Back")

    def _pick_folder(self, variable: tk.StringVar, title: str) -> bool:
        current = variable.get()
        chosen = filedialog.askdirectory(
            title=title, initialdir=current if Path(current).is_dir() else str(self.PROJECT_DIR))
        if not chosen:
            return False
        variable.set(chosen)
        return True

    def _open_folder(self, folder: str) -> None:
        path = Path(folder)
        if not path.is_dir():
            show_info(self.root, "Folder not found", f"'{folder}' does not exist yet.")
            return
        try:
            if sys.platform == "win32":
                os.startfile(str(path))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except OSError as exc:
            show_error(self.root, "Could not open folder", str(exc))

    # -- course (Panda Video) ------------------------------------------------

    def _build_course_frame(self) -> None:
        frame = self.mode_frames["course"]

        card = self._card(frame, "Course", "lessons hosted on Panda Video, listed in a manifest.json")
        card.grid(row=0, column=0, sticky="ew", pady=(8, 12))
        row = ctk.CTkFrame(card, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(10, 4))
        self.course_manifest_var = tk.StringVar(value="No manifest selected")
        self._entry(row, self.course_manifest_var, readonly=True).pack(
            side="left", fill="x", expand=True, padx=(0, 10))
        browse = self._button(row, "Browse…", self._browse_course_manifest, primary=True)
        browse.pack(side="left")
        script = self._button(row, "Copy manifest script", self._copy_manifest_script)
        script.pack(side="left", padx=(8, 0))

        self._hint(card, "How to get the manifest:  1) Log in to the course site in your browser "
                         "and open any lesson.  2) Press F12, open the Console tab, paste the script "
                         "(button above) and press Enter.  3) Keep the tab open until manifest.json "
                         "downloads (about one lesson per second), then pick it here.  Only lessons "
                         "you can already watch are listed; nothing is bypassed."
                   ).pack(fill="x", padx=16, pady=(2, 6))

        site = ctk.CTkFrame(card, fg_color="transparent")
        site.pack(fill="x", padx=16, pady=(0, 14))
        ctk.CTkLabel(site, text="Course site", text_color=color("text_muted"),
                     font=ctk.CTkFont(size=12)).pack(side="left", padx=(0, 12))
        self.course_referer_var = tk.StringVar(
            value=self.settings.get("course_referer", course.REFERER))
        referer_entry = self._entry(site, self.course_referer_var)
        referer_entry.pack(side="left", fill="x", expand=True)
        self.mode_controls += [browse, script, referer_entry]

        modules = self._card(frame, "Modules", "choose what to transcribe")
        modules.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        toolbar = ctk.CTkFrame(modules, fg_color="transparent")
        toolbar.pack(fill="x", padx=16, pady=(10, 8))
        all_button = self._button(toolbar, "All", lambda: self._select_course_modules("all"))
        none_button = self._button(toolbar, "None", lambda: self._select_course_modules("none"))
        todo_button = self._button(toolbar, "Unfinished only",
                                   lambda: self._select_course_modules("todo"))
        all_button.pack(side="left")
        none_button.pack(side="left", padx=8)
        todo_button.pack(side="left")
        self.course_summary_label = ctk.CTkLabel(
            toolbar, text="", anchor="e", text_color=color("text_muted"),
            font=ctk.CTkFont(size=11, weight="bold"))
        self.course_summary_label.pack(side="right")
        self.course_module_list = ctk.CTkScrollableFrame(
            modules, fg_color=color("surface_alt"), corner_radius=8, height=230)
        self.course_module_list.pack(fill="both", expand=True, padx=16, pady=(0, 14))
        self.course_module_list.grid_columnconfigure(0, weight=1)
        self.course_empty_label = ctk.CTkLabel(
            self.course_module_list, text="\nLoad a manifest to see the course modules.\n",
            text_color=color("text_muted"), font=ctk.CTkFont(size=12))
        self.course_empty_label.grid(row=0, column=0, pady=20)
        self.mode_controls += [all_button, none_button, todo_button]

        self._build_transcription_card(
            frame, "course", row=2, default_language="Portuguese",
            default_prompt=course.DEFAULT_PROMPT, default_hotwords=course.DEFAULT_HOTWORDS)

        out = self._card(frame, "Output folder",
                         "one folder per module, one .md per lesson and one .md per module")
        out.grid(row=3, column=0, sticky="ew", pady=(0, 14))
        self.course_out_var = tk.StringVar(
            value=self.settings.get("course_out", str(self.PROJECT_DIR / "transcricoes")))
        folder_row, buttons = self._folder_row(
            out, self.course_out_var, self._browse_course_output,
            lambda: self._open_folder(self.course_out_var.get()))
        folder_row.pack(fill="x", padx=16, pady=(10, 14))
        self.mode_controls += buttons[:1]

        saved = Path(self.settings.get("course_manifest", ""))
        if saved.is_file():
            self._load_course_manifest(saved, quiet=True)

    def _course_out(self) -> Path:
        return Path(self.course_out_var.get())

    def _browse_course_manifest(self) -> None:
        chosen = filedialog.askopenfilename(
            title="Select the course manifest.json",
            filetypes=[("Manifest", "*.json"), ("All files", "*.*")],
            initialdir=str(self.PROJECT_DIR))
        if chosen:
            self._load_course_manifest(Path(chosen))

    def _browse_course_output(self) -> None:
        if self._pick_folder(self.course_out_var, "Folder for the course transcripts"):
            self._refresh_course_counts()

    def _copy_manifest_script(self) -> None:
        try:
            script = self.MANIFEST_SCRIPT.read_text(encoding="utf-8")
        except OSError:
            show_error(self.root, "Script not found",
                       f"Could not read {self.MANIFEST_SCRIPT.name} next to the app.")
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(script)
        self._set_status("Manifest script copied — paste it into the course site's console "
                         "(F12 → Console) and press Enter.")

    def _load_course_manifest(self, path: Path, quiet: bool = False) -> bool:
        try:
            modules = course.load_manifest(path)
            if not isinstance(modules, list) or not modules:
                raise ValueError("the file has no modules")
            for module in modules:
                module["module"], module["lessons"]  # noqa: B018 — validates the shape
                for lesson in module["lessons"]:
                    lesson["title"]  # noqa: B018
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if not quiet:
                show_error(self.root, "Invalid manifest",
                           f"'{path.name}' is not a valid course manifest ({exc}).\n\n"
                           "Build it with the manifest script: see the steps on this page.")
            return False
        self.course_modules = modules
        self.course_manifest_path = path
        self.course_manifest_var.set(str(path))
        self._render_course_modules()
        return True

    def _render_course_modules(self) -> None:
        for child in self.course_module_list.winfo_children():
            child.destroy()
        self.course_module_vars = []
        self.course_count_labels = []
        self.course_boxes = []
        rows = course.module_summary(self.course_modules, self._course_out())
        for index, (number, name, with_video, done) in enumerate(rows):
            var = tk.BooleanVar(value=True)
            var.trace_add("write", lambda *_a: self._update_course_summary())
            box = ctk.CTkCheckBox(
                self.course_module_list, text=f"{number:02d}   {name}", variable=var,
                checkbox_width=18, checkbox_height=18, corner_radius=5, border_width=2,
                font=ctk.CTkFont(size=12), text_color=color("text"),
                fg_color=color("accent"), hover_color=color("accent_hover"),
                border_color=color("border"))
            box.grid(row=index, column=0, sticky="w", padx=8, pady=3)
            count = ctk.CTkLabel(self.course_module_list, text="", anchor="e",
                                 text_color=color("text_muted"), font=ctk.CTkFont(size=11))
            count.grid(row=index, column=1, sticky="e", padx=(12, 10))
            self.course_module_vars.append(var)
            self.course_count_labels.append(count)
            self.course_boxes.append(box)
        self._refresh_course_counts()

    def _refresh_course_counts(self) -> None:
        if not self.course_modules:
            return
        self.course_progress = course.module_summary(self.course_modules, self._course_out())
        for label, (_n, _name, with_video, done) in zip(self.course_count_labels,
                                                        self.course_progress):
            finished = with_video > 0 and done >= with_video
            label.configure(text=f"{done}/{with_video} done",
                            text_color=color("success" if finished else "text_muted"))
        self._update_course_summary()

    def _update_course_summary(self) -> None:
        if not self.course_modules or not self.course_progress:
            self.course_summary_label.configure(text="")
            return
        chosen = [row for row, var in zip(self.course_progress, self.course_module_vars)
                  if var.get()]
        todo = sum(with_video - done for _n, _name, with_video, done in chosen)
        self.course_summary_label.configure(
            text=f"{len(chosen)} of {len(self.course_progress)} modules · {todo} lessons to do")

    def _select_course_modules(self, how: str) -> None:
        for var, (_n, _name, with_video, done) in zip(self.course_module_vars,
                                                      self.course_progress):
            var.set({"all": True, "none": False,
                     "todo": done < with_video}[how])

    def _start_course(self) -> None:
        if not self.course_modules:
            show_warning(self.root, "No manifest",
                         "Choose the course's manifest.json first. The page explains how "
                         "to build it.")
            return
        selected = [number for number, var in enumerate(self.course_module_vars, 1) if var.get()]
        if not selected:
            show_warning(self.root, "No module selected", "Tick at least one module.")
            return
        out = self._course_out()
        try:
            out.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            show_error(self.root, "Output folder", f"Cannot use '{out}': {exc}")
            return
        referer = self.course_referer_var.get().strip()
        if not referer.startswith("http"):
            show_error(self.root, "Course site",
                       "The course site must be a full address, e.g. https://academy.example.com/")
            return
        if not self._vram_ok():
            return
        params = {**self._transcription_options("course"), "modules": self.course_modules,
                  "out": out, "referer": referer,
                  "wanted": None if len(selected) == len(self.course_module_vars) else set(selected)}
        self._persist_settings()
        self._begin_batch(lambda: self._course_worker(params))

    def _course_worker(self, p: Dict[str, Any]) -> None:
        try:
            summary = course.run_course(
                p["modules"], p["out"], lambda: self._load_batch_model(p), wanted=p["wanted"],
                language=p["language"], prompt=p["prompt"], hotwords=p["hotwords"],
                timestamps=p["timestamps"], referer=p["referer"],
                cancel=self.cancel_event, emit=self._batch_emit)
            self.event_queue.put(("batch_summary", ("course", summary)))
        except Exception as exc:
            traceback.print_exc()
            self.event_queue.put(("error", f"Course transcription failed: {exc}"))
        finally:
            self.event_queue.put(("finish", None))

    # -- Telegram ------------------------------------------------------------

    def _build_telegram_frame(self) -> None:
        frame = self.mode_frames["telegram"]

        account = self._card(frame, "Account", "your own account; only groups you already belong to")
        account.grid(row=0, column=0, sticky="ew", pady=(8, 12))
        row = ctk.CTkFrame(account, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(10, 4))
        self.tg_status_label = ctk.CTkLabel(
            row, text="Not checked yet", anchor="w", text_color=color("text_muted"),
            font=ctk.CTkFont(size=12, weight="bold"))
        self.tg_status_label.pack(side="left", fill="x", expand=True)
        self.tg_keys_button = self._button(row, "API keys…", self._telegram_api_keys)
        self.tg_keys_button.pack(side="right")
        self.tg_login_button = self._button(row, "Log in…", self._telegram_login, primary=True)
        self.tg_login_button.pack(side="right", padx=8)
        self._hint(account, "You need an api_id and api_hash from my.telegram.org (API development "
                            "tools). Telegram sends the login code to your own app; type it here, "
                            "nothing is stored except the session file telegram.session, which "
                            "works like a password — keep it private. Media saved with "
                            "“restrict saving content” is skipped, never bypassed."
                   ).pack(fill="x", padx=16, pady=(2, 14))

        group = self._card(frame, "Group", "scan lists the videos and audios without downloading")
        group.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        pick = ctk.CTkFrame(group, fg_color="transparent")
        pick.pack(fill="x", padx=16, pady=(10, 4))
        self.tg_group_var = tk.StringVar(value=self.settings.get("tg_group", ""))
        self.tg_group_entry = self._entry(pick, self.tg_group_var)
        self.tg_group_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.tg_browse_button = self._button(pick, "Browse groups…", self._open_group_picker,
                                             primary=True)
        self.tg_browse_button.pack(side="left")
        self._hint(group, "Press “Browse groups…” to search and filter your chats, or type a name, "
                          "an id, @username or a link (a web.telegram.org address also works)."
                   ).pack(fill="x", padx=16, pady=(0, 6))

        filters = ctk.CTkFrame(group, fg_color="transparent")
        filters.pack(fill="x", padx=16, pady=(0, 6))
        self.tg_topic_var = tk.StringVar(value=self.settings.get("tg_topic", ""))
        self.tg_since_var = tk.StringVar(value=self.settings.get("tg_since", ""))
        self.tg_until_var = tk.StringVar(value=self.settings.get("tg_until", ""))
        for text, var, width in (("Topic id", self.tg_topic_var, 90),
                                 ("From (YYYY-MM-DD)", self.tg_since_var, 130),
                                 ("Until", self.tg_until_var, 130)):
            ctk.CTkLabel(filters, text=text, text_color=color("text_muted"),
                         font=ctk.CTkFont(size=12)).pack(side="left", padx=(0, 8))
            self._entry(filters, var, width=width).pack(side="left", padx=(0, 18))
        self.tg_documents_var = tk.BooleanVar(value=self.settings.get("tg_documents", False))
        self.tg_documents_switch = self._switch(
            filters, "Include media sent as files (slower)", self.tg_documents_var)
        self.tg_documents_switch.pack(side="left")

        scan = ctk.CTkFrame(group, fg_color="transparent")
        scan.pack(fill="x", padx=16, pady=(4, 14))
        self.tg_scan_button = self._button(scan, "Scan group", self._telegram_scan, primary=True)
        self.tg_scan_button.pack(side="left")
        self.tg_scan_label = ctk.CTkLabel(
            scan, text="Scan first: it counts the videos, hours and disk space.", anchor="w",
            text_color=color("text_muted"), font=ctk.CTkFont(size=12))
        self.tg_scan_label.pack(side="left", padx=14)
        # Off at every launch on purpose (not persisted): it must be a conscious choice each time.
        self.tg_protected_var = tk.BooleanVar(value=False)
        self.tg_protected_switch = self._switch(
            scan, "Include saving-restricted content", self.tg_protected_var)
        self.tg_protected_switch.configure(command=self._on_protected_toggled)
        self.tg_protected_switch.pack(side="right")

        self._build_goal_card(frame, row=2)
        self._build_transcription_card(
            frame, "telegram", row=3, default_language="Portuguese",
            default_prompt="", default_hotwords="")

        folders = self._card(frame, "Folders", "where the results go")
        folders.grid(row=4, column=0, sticky="ew", pady=(0, 14))
        inner = ctk.CTkFrame(folders, fg_color="transparent")
        inner.pack(fill="x", padx=16, pady=(10, 14))
        inner.grid_columnconfigure(1, weight=1)
        self.tg_out_var = tk.StringVar(
            value=self.settings.get("tg_out", str(self.PROJECT_DIR / "transcricoes_telegram")))
        self.tg_videos_var = tk.StringVar(
            value=self.settings.get("tg_videos", str(self.PROJECT_DIR / "videos_telegram")))
        self.tg_out_label = ctk.CTkLabel(inner, text="Transcripts", anchor="w",
                                         text_color=color("text_muted"), font=ctk.CTkFont(size=12))
        self.tg_out_label.grid(row=0, column=0, sticky="w", padx=(0, 12), pady=6)
        self.tg_out_row, out_buttons = self._folder_row(
            inner, self.tg_out_var,
            lambda: self._pick_folder(self.tg_out_var, "Folder for the Telegram transcripts"),
            lambda: self._open_folder(self.tg_out_var.get()))
        self.tg_out_row.grid(row=0, column=1, sticky="ew", pady=6)
        self.tg_videos_label = ctk.CTkLabel(inner, text="Videos", anchor="w",
                                            text_color=color("text_muted"), font=ctk.CTkFont(size=12))
        self.tg_videos_label.grid(row=1, column=0, sticky="w", padx=(0, 12), pady=6)
        self.tg_videos_row, video_buttons = self._folder_row(
            inner, self.tg_videos_var,
            lambda: self._pick_folder(self.tg_videos_var, "Folder where the videos are kept"),
            lambda: self._open_folder(self.tg_videos_var.get()))
        self.tg_videos_row.grid(row=1, column=1, sticky="ew", pady=6)
        self.tg_folders_hint = self._hint(inner, "")
        self.tg_folders_hint.grid(row=2, column=1, sticky="w")
        self.tg_clean_button = self._button(inner, "Clean leftovers", self._telegram_clean)
        self.tg_clean_button.grid(row=3, column=1, sticky="w", pady=(8, 0))

        self.mode_controls += [self.tg_keys_button, self.tg_login_button, self.tg_group_entry,
                               self.tg_browse_button, self.tg_documents_switch,
                               self.tg_scan_button, out_buttons[0], video_buttons[0],
                               self.tg_clean_button]
        self._update_goal_ui()

    GOALS = (
        ("transcribe", "Transcription only",
         "Each video is downloaded, transcribed and deleted. You keep only the text."),
        ("download", "Videos only",
         "Downloads and keeps the videos. No transcription: no model, no GPU needed."),
        ("both", "Videos + transcription",
         "Keeps the videos and also writes the text."),
    )
    GOAL_HINTS = {
        "transcribe": "Videos are fetched one at a time into a temporary folder and deleted right "
                      "after being transcribed. Already transcribed items are skipped on a re-run.",
        "download": "Videos are saved as they are. Files already downloaded are skipped, so a "
                    "stopped run can resume.",
        "both": "Videos can be large: pick a drive with enough free space. Already done items "
                "are skipped, so a stopped run can resume.",
    }

    def _build_goal_card(self, parent, row: int) -> None:
        """The main choice of Telegram mode, so it sits in plain sight rather than in a switch."""
        card = self._card(parent, "What do you want?", "pick one; the options below adapt to it")
        card.grid(row=row, column=0, sticky="ew", pady=(0, 12))
        options = ctk.CTkFrame(card, fg_color="transparent")
        options.pack(fill="x", padx=16, pady=(10, 14))
        for column in range(len(self.GOALS)):
            options.grid_columnconfigure(column, weight=1, uniform="goal")

        saved = self.settings.get("tg_goal")
        if saved not in {key for key, _t, _d in self.GOALS}:  # older versions had a switch
            saved = "both" if self.settings.get("tg_keep", True) else "transcribe"
        self.tg_goal_var = tk.StringVar(value=saved)

        for column, (key, title, text) in enumerate(self.GOALS):
            box = ctk.CTkFrame(options, corner_radius=10, border_width=2, cursor="hand2",
                               fg_color=color("surface_alt"), border_color=color("border"))
            box.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else 10, 0))
            heading = ctk.CTkLabel(box, text=title, anchor="w", text_color=color("text"),
                                   font=ctk.CTkFont(size=14, weight="bold"))
            heading.pack(fill="x", padx=14, pady=(12, 2))
            body = ctk.CTkLabel(box, text=text, anchor="w", justify="left", wraplength=250,
                                text_color=color("text_muted"), font=ctk.CTkFont(size=12))
            body.pack(fill="x", padx=14, pady=(0, 12))
            for widget in (box, heading, body):
                widget.bind("<Button-1>", lambda _e, k=key: self._set_goal(k))
            self.goal_cards[key] = (box, heading, body)

    def _set_goal(self, goal: str) -> None:
        if self.is_processing or goal == self.tg_goal_var.get():
            return
        self.tg_goal_var.set(goal)
        self._update_goal_ui()

    def _update_goal_ui(self) -> None:
        """Highlight the chosen goal and show only the options that matter for it."""
        goal = self.tg_goal_var.get()
        for key, (box, heading, _body) in self.goal_cards.items():
            selected = key == goal
            box.configure(fg_color=color("info_bg") if selected else color("surface_alt"),
                          border_color=color("accent") if selected else color("border"))
            heading.configure(text_color=color("accent") if selected else color("text"))

        # Nothing to configure for transcription when only downloading, and nothing to say
        # about a videos folder when the videos are deleted straight away.
        card = self.transcription_cards.get("telegram")
        if card is not None:
            card.grid() if goal != "download" else card.grid_remove()
        for widget, shown in ((self.tg_out_label, goal != "download"),
                              (self.tg_out_row, goal != "download"),
                              (self.tg_videos_label, goal != "transcribe"),
                              (self.tg_videos_row, goal != "transcribe")):
            widget.grid() if shown else widget.grid_remove()
        self.tg_folders_hint.configure(text=self.GOAL_HINTS[goal])
        self._sync_start_label()

    def _sync_start_label(self) -> None:
        """The footer button says what it will do."""
        button = getattr(self, "start_button", None)  # the footer is built after this frame
        if button is not None:
            downloading = self.mode == "telegram" and self.tg_goal_var.get() == "download"
            button.configure(text="Download" if downloading else "Transcribe")

    def _import_telegram(self):
        try:
            import telegram_transcribe as tg
        except ImportError as exc:
            show_error(self.root, "Telegram support missing",
                       "The 'telethon' package is not installed.\n\nInstall it with:\n\n"
                       f"    {Path(sys.executable).name} -m pip install -r requirements.txt\n\n"
                       f"({exc})")
            return None
        return tg

    def _run_async(self, label: str, factory: Callable, on_done: Callable,
                   button: Optional[ctk.CTkButton] = None) -> None:
        """Run an asyncio coroutine on a worker thread; results come back via the queue."""
        if button is not None:
            button.configure(state="disabled")
        self._set_status(label)

        def target() -> None:
            try:
                result = asyncio.run(factory())
                self.event_queue.put(("async_done", (on_done, button, result)))
            except Exception as exc:
                if exc.__class__.__name__ != "TelegramError":
                    traceback.print_exc()
                self.event_queue.put(("async_error", (button, str(exc) or exc.__class__.__name__)))

        threading.Thread(target=target, daemon=True).start()

    @staticmethod
    def _enable_button(button: Optional[ctk.CTkButton]) -> None:
        if button is None:
            return
        try:
            button.configure(state="normal")
        except tk.TclError:
            pass  # the window that owned it (e.g. the group picker) was closed meanwhile

    def _set_account_status(self, text: str, tone: str) -> None:
        self.tg_status_label.configure(text=text, text_color=color(tone))

    def _refresh_telegram_account(self) -> None:
        tg = self._import_telegram()
        if tg is None:
            self._set_account_status("Telegram support is not installed", "danger")
            return
        if not tg.has_credentials():
            self._set_account_status("API keys missing — click “API keys…”", "warning")
            return
        self._run_async("Checking the Telegram login…",
                        lambda: tg.account_label(tg.DEFAULT_SESSION), self._on_telegram_account)

    def _on_telegram_account(self, label: Optional[str]) -> None:
        if label:
            self._set_account_status(f"Logged in as {label}", "success")
        else:
            self._set_account_status("Not logged in — click “Log in…”", "warning")
        self._set_status("Ready")

    def _telegram_api_keys(self) -> bool:
        tg = self._import_telegram()
        if tg is None:
            return False
        values = FormDialog.ask(
            self.root, "Telegram API keys",
            "Create them at my.telegram.org → “API development tools”. They identify this app "
            "to Telegram; they are not your password. They are saved to the .env file next to "
            "the app, which git ignores.",
            [("api_id (a number)", False), ("api_hash", True)], ok="Save")
        if not values:
            return False
        try:
            tg.save_credentials(values[0], values[1])
        except tg.TelegramError as exc:
            show_error(self.root, "API keys", str(exc))
            return False
        self._refresh_telegram_account()
        return True

    def _telegram_login(self) -> None:
        tg = self._import_telegram()
        if tg is None:
            return
        if not tg.has_credentials() and not self._telegram_api_keys():
            return
        self._run_async("Logging in to Telegram…",
                        lambda: tg.login(tg.DEFAULT_SESSION, self._ask_from_thread(tg)),
                        self._on_telegram_logged_in, button=self.tg_login_button)

    def _ask_from_thread(self, tg) -> Callable[[str], str]:
        """Prompt callback for the login worker: asks the main thread, waits for the answer."""
        prompts = {
            "phone": ("Telegram login", "Phone number of your Telegram account, with country code "
                      "(for example +5511999999999).", [("Phone", False)]),
            "code": ("Telegram login", "Telegram sent a login code to your Telegram app (or by "
                     "SMS). Enter it here.", [("Code", False)]),
            "password": ("Two-step verification", "Enter your Telegram two-step verification "
                         "password.", [("Password", True)]),
        }

        def ask(field: str) -> str:
            title, message, fields = prompts[field]
            box: Dict[str, Any] = {"value": None}
            done = threading.Event()
            self.event_queue.put(("ask_input", (title, message, fields, box, done)))
            done.wait()
            if not box["value"]:
                raise tg.TelegramError("Login cancelled.")
            return box["value"][0].strip()

        return ask

    def _on_telegram_logged_in(self, name: str) -> None:
        self._set_account_status(f"Logged in as {name}", "success")
        self._set_status("Telegram login complete.")

    def _open_group_picker(self) -> None:
        if self.group_picker is not None and self.group_picker.winfo_exists():
            self.group_picker.lift()
            self.group_picker.focus_force()
            return
        if self._import_telegram() is None:
            return
        self.group_picker = GroupPicker(
            self.root, self.tg_groups_data, on_select=self._on_group_picked,
            on_refresh=self._telegram_refresh_groups, on_count=self._telegram_count_videos,
            on_close=lambda: setattr(self, "group_picker", None))
        if not self.tg_groups_data:  # first time: nothing cached yet
            self._telegram_refresh_groups()

    def _on_group_picked(self, group: Dict[str, Any]) -> None:
        self.tg_group_var.set(group["title"])
        self.tg_selected = {"text": group["title"], "id": str(group["id"])}
        self.tg_manifest = None
        self.tg_scan_label.configure(text="Scan first: it counts the videos, hours and disk space.",
                                     text_color=color("text_muted"))
        self._set_status(f"Group selected: {group['title']}")

    def _telegram_refresh_groups(self) -> None:
        tg = self._import_telegram()
        if tg is None:
            return

        async def go():
            client = await tg.connect(tg.DEFAULT_SESSION)
            try:
                return await tg.list_groups(client)
            finally:
                await client.disconnect()

        picker = self.group_picker
        self._run_async("Loading your groups…", go, self._on_telegram_groups,
                        button=picker.refresh_button if picker else None)

    def _on_telegram_groups(self, groups: List[Dict[str, Any]]) -> None:
        known = {g["id"]: g for g in self.tg_groups_data}
        for group in groups:  # keep the video counts already gathered
            old = known.get(group["id"], {})
            for key in ("videos", "audios"):
                if key in old:
                    group[key] = old[key]
        self.tg_groups_data = groups
        save_groups_cache(groups)
        if self.group_picker is not None and self.group_picker.winfo_exists():
            self.group_picker.set_groups(groups)
        self._set_status(f"{len(groups)} groups and channels loaded.")

    def _telegram_count_videos(self, group_ids: List[int]) -> None:
        tg = self._import_telegram()
        if tg is None:
            return

        async def go():
            client = await tg.connect(tg.DEFAULT_SESSION)
            try:
                return await tg.count_media(
                    client, group_ids,
                    emit=lambda _kind, **d: self.event_queue.put(
                        ("status", f"Counting videos… {d['done']}/{d['total']}")))
            finally:
                await client.disconnect()

        picker = self.group_picker
        self._run_async(f"Counting videos in {len(group_ids)} groups…", go,
                        self._on_telegram_counts,
                        button=picker.count_button if picker else None)

    def _on_telegram_counts(self, counts: Dict[int, Optional[Dict[str, int]]]) -> None:
        by_id = {g["id"]: g for g in self.tg_groups_data}
        for group_id, result in counts.items():
            if result is not None and group_id in by_id:
                by_id[group_id].update(result)
        save_groups_cache(self.tg_groups_data)
        if self.group_picker is not None and self.group_picker.winfo_exists():
            self.group_picker.set_groups(self.tg_groups_data)
        unreadable = sum(1 for r in counts.values() if r is None)
        self._set_status(f"Counted {len(counts) - unreadable} groups"
                         + (f" ({unreadable} could not be read)." if unreadable else "."))

    def _telegram_scan(self) -> None:
        tg = self._import_telegram()
        if tg is None:
            return
        typed = self.tg_group_var.get().strip()
        if not typed:
            show_warning(self.root, "No group", "Pick or type a group first.")
            return
        # A group picked from the list is looked up by id; anything typed goes as typed.
        group_text = (self.tg_selected["id"]
                      if self.tg_selected["id"] and typed == self.tg_selected["text"] else typed)
        topic_text = self.tg_topic_var.get().strip()
        try:
            topic = int(topic_text) if topic_text else None
            since = self.tg_since_var.get().strip() or None
            until = self.tg_until_var.get().strip() or None
            for value in (since, until):
                if value:
                    datetime.date.fromisoformat(value)
        except ValueError:
            show_error(self.root, "Invalid filter",
                       "The topic id must be a number and dates must look like 2026-03-31.")
            return
        out = Path(self.tg_out_var.get())
        try:
            out.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            show_error(self.root, "Transcripts folder", f"Cannot use '{out}': {exc}")
            return
        manifest_path = out / "telegram_manifest.json"
        include_documents = self.tg_documents_var.get()

        async def go():
            client = await tg.connect(tg.DEFAULT_SESSION)
            try:
                return await tg.scan_group(
                    client, group_text, topic=topic, since=since, until=until,
                    include_documents=include_documents, out=manifest_path,
                    emit=lambda _kind, **d: self.event_queue.put(("status", d.get("text", ""))))
            finally:
                await client.disconnect()

        self.tg_manifest = None
        self._run_async("Scanning the group…", go, self._on_telegram_scanned,
                        button=self.tg_scan_button)

    def _telegram_clean(self) -> None:
        """Delete .part files and tg_* temp folders left behind by an interrupted run."""
        tg = self._import_telegram()
        if tg is None or self.is_processing:
            return
        removed, freed = tg.clean_leftovers(self.tg_videos_var.get().strip() or None)
        if removed:
            show_success(self.root, "Cleaned",
                         f"Removed {removed} leftover item(s) and freed {tg.readable_size(freed)}.")
        else:
            show_success(self.root, "Nothing to clean",
                         "No unfinished downloads or temporary folders were found.")

    def _on_protected_toggled(self) -> None:
        """Turning it on asks first; turning it off, or declining, just returns to the default."""
        if self.tg_protected_var.get() and not ask_yes_no(
                self.root, "Include saving-restricted content",
                "Some chats and messages have “restrict saving content” turned on by their "
                "owner. By default LocalScribe skips them.\n\nTurn this on only for content "
                "that is yours, or that you have the right to keep. Telegram's terms and the "
                "law that applies to you are your responsibility.\n\nIt downloads with your own "
                "account, and the setting returns to off the next time the app starts.",
                yes="Include them", no="Keep skipping"):
            self.tg_protected_var.set(False)
        self._refresh_scan_label()

    def _refresh_scan_label(self) -> None:
        if self.tg_manifest and not self.is_processing:
            self._on_telegram_scanned(self.tg_manifest)

    def _on_telegram_scanned(self, manifest: Dict[str, Any]) -> None:
        tg = self._import_telegram()
        self.tg_manifest = manifest
        include = self.tg_protected_var.get()
        stats = tg.manifest_stats(manifest, include)
        if not stats["items"]:
            self.tg_scan_label.configure(text="No videos or audios found with these filters.",
                                         text_color=color("warning"))
        elif not stats["usable"]:
            self.tg_scan_label.configure(
                text=(f"⚠  {stats['items']} videos found (~{stats['hours_all']:.1f} h), but the group "
                      "restricts saving on all of them — none can be downloaded."),
                text_color=color("danger"))
        else:
            text = (f"{stats['videos']} videos · {stats['audios']} audios · "
                    f"~{stats['hours']:.1f} h · ~{stats['gigabytes']:.1f} GB on disk")
            restricted = sum(i["protected"] for i in manifest["items"])
            if restricted and include:
                text += f" · {restricted} with saving restricted (included)"
            elif stats["protected"]:
                text += f" · {stats['protected']} with saving restricted (skipped)"
            self.tg_scan_label.configure(text=text, text_color=color("success"))
        self._set_status(f"Scan of '{manifest['group']['title']}' complete.")

    def _start_telegram(self) -> None:
        tg = self._import_telegram()
        if tg is None:
            return
        manifest = self.tg_manifest
        if not manifest or not manifest["items"]:
            show_warning(self.root, "Scan first",
                         "Pick a group and press “Scan group”. It lists what will be "
                         "downloaded, with hours and disk space, before anything is fetched.")
            return
        out, videos = Path(self.tg_out_var.get()), Path(self.tg_videos_var.get())
        goal = self.tg_goal_var.get()
        keep, transcribe = goal != "transcribe", goal != "download"
        try:
            if transcribe:
                out.mkdir(parents=True, exist_ok=True)
            if keep:
                videos.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            show_error(self.root, "Folders", f"Cannot use the selected folders: {exc}")
            return
        include_protected = self.tg_protected_var.get()
        stats = tg.manifest_stats(manifest, include_protected)
        if not stats["usable"]:
            show_warning(self.root, "Nothing to download",
                         f"All {stats['items']} items in this scan are in a chat or message with "
                         "“restrict saving content”, and they are being skipped.\n\nTurn on "
                         "“Include saving-restricted content” if they are yours to keep, ask a "
                         "group admin to lift the restriction, or pick another group.")
            return
        if keep:
            free_gb = shutil.disk_usage(videos).free / 1024 ** 3
            if stats["gigabytes"] + 2 > free_gb and not ask_yes_no(
                self.root, "Low disk space",
                f"The videos need about {stats['gigabytes']:.1f} GB, but only {free_gb:.1f} GB "
                f"are free on that drive.\n\nItems that do not fit are reported as failed "
                "and the rest continue. Continue anyway?", yes="Continue", no="Go Back"):
                return
        if transcribe and not self._vram_ok():
            return  # downloading only never touches the model
        params = {**self._transcription_options("telegram"), "manifest": manifest,
                  "out": out, "videos": videos, "keep": keep, "transcribe": transcribe,
                  "include_protected": include_protected}
        self._persist_settings()
        self._begin_batch(lambda: self._telegram_worker(tg, params))

    def _telegram_worker(self, tg, p: Dict[str, Any]) -> None:
        async def go():
            client = await tg.connect(tg.DEFAULT_SESSION)
            try:
                return await tg.run_manifest(
                    client, p["manifest"], lambda: self._load_batch_model(p), out=p["out"],
                    videos_dir=p["videos"], keep_videos=p["keep"], transcribe=p["transcribe"],
                    language=p["language"],
                    prompt=p["prompt"] or None, hotwords=p["hotwords"] or None,
                    timestamps=p["timestamps"], include_protected=p["include_protected"],
                    cancel=self.cancel_event, emit=self._batch_emit)
            finally:
                await client.disconnect()

        try:
            summary = asyncio.run(go())
            self.event_queue.put(("batch_summary", ("telegram", summary)))
        except Exception as exc:
            if exc.__class__.__name__ != "TelegramError":
                traceback.print_exc()
            self.event_queue.put(("error", f"Telegram run failed: {exc}"))
        finally:
            self.event_queue.put(("finish", None))

    # -- shared by the course and Telegram batches ---------------------------

    def _begin_batch(self, target: Callable[[], None]) -> None:
        self.is_processing = True
        self.cancel_event.clear()
        self.batch_stats = {"done": 0, "total": 0}
        self._set_controls_enabled(False)
        self.cancel_button.configure(state="normal")
        self.total_bar.set(0)
        self.task_bar.set(0)
        threading.Thread(target=target, daemon=True).start()

    def _load_batch_model(self, p: Dict[str, Any]) -> Any:
        """Runs on the worker thread, only if there is something to transcribe."""
        if self.backend.name != FasterWhisperBackend.name:
            self.backend.unload()
            self.backend = FasterWhisperBackend()
        self.event_queue.put(("status", f"Loading model '{p['model_name']}' "
                                        f"({self.device_info.device}/{p['compute']})…"))
        self.backend.load(p["model_name"], self.device_info.device, p["compute"])
        return self.backend.model

    def _batch_emit(self, kind: str, **data: Any) -> None:
        self.event_queue.put(("batch_event", (kind, data)))

    def _on_batch_event(self, kind: str, data: Dict[str, Any]) -> None:
        stats = self.batch_stats
        if kind == "plan":
            stats["total"] = data["pending"]
            note = f" · {data['skipped']} already done" if data.get("skipped") else ""
            action = "download" if data.get("mode") == "download" else "transcribe"
            self._set_status(f"{data['pending']} to {action}{note}")
        elif kind in ("lesson", "transcribe", "download"):
            total = max(data.get("total", stats["total"]), 1)
            verb = {"download": "Downloading", "transcribe": "Transcribing"}.get(kind, "")
            self._set_status(f"{verb + ' ' if verb else ''}[{data['index']}/{total}] "
                             f"{data['label']}"[:140])
            if kind != "download":
                self.task_bar.set(0)
        elif kind == "progress":
            self.task_bar.set(max(0.0, min(float(data["fraction"]), 1.0)))
        elif kind == "download_progress":
            # Status line only: the task bar belongs to the transcription running in parallel.
            tg = sys.modules.get("telegram_transcribe")
            if tg is not None and data["size"]:
                self._set_status(
                    f"Downloading [{data['index']}/{max(data['total'], 1)}] {data['label']} — "
                    f"{100 * data['current'] / data['size']:.0f}% of {tg.readable_size(data['size'])}"
                    f" · {tg.readable_size(data['speed'])}/s · {tg.readable_time(data['eta'])} left"
                    [:160])
        elif kind == "memory_wait":
            self._set_status(f"Low RAM ({data['available_mb']:.0f} MB free, need "
                             f"{data['needed_mb']} MB) — waiting {data['waited']}s. "
                             "Close other apps (Docker/WSL, browsers) to resume.")
        elif kind == "cleaned":
            self._set_status(f"Removed {data['removed']} leftover item(s) from an earlier run.")
        elif kind == "ok":
            stats["done"] += 1
            self.total_bar.set(min(stats["done"] / max(stats["total"], 1), 1.0))
            self._set_status(f"✓ {data['label']}"[:140])
        elif kind == "error":
            self._set_status(f"✗ {data['label']} — {data['error']}"[:160])
        elif kind == "protected":
            self._set_status(f"Skipped (saving restricted): {data['label']}"[:140])

    def _on_batch_summary(self, payload: Tuple[str, Dict[str, Any]]) -> None:
        mode, summary = payload
        if mode == "course":
            self._refresh_course_counts()
        if summary["cancelled"]:
            return
        hours = summary["seconds"] / 3600
        downloading = summary.get("mode") == "download"
        lines = [f"{'Downloaded' if downloading else 'Transcribed'}: {summary['ok']}  ·  "
                 f"already done: {summary['skipped']}  ·  failed: {len(summary['failed'])}"]
        if summary.get("protected"):
            lines.append(f"Skipped (saving restricted): {len(summary['protected'])}")
        lines.append(f"{'Video downloaded' if downloading else 'Audio transcribed'}: {hours:.1f} h")
        if summary["failed"]:
            lines.append("\nFailed items (run again to retry only these):")
            lines += [f"  • {label} — {error}"[:150] for label, error in summary["failed"][:8]]
            if len(summary["failed"]) > 8:
                lines.append(f"  … and {len(summary['failed']) - 8} more")
        text = "\n".join(lines)
        (show_warning if summary["failed"] else show_success)(self.root, "Batch finished", text)

    # -- FFmpeg (optional) ---------------------------------------------------
    #
    # FFmpeg is no longer required: PyAV, a faster-whisper dependency, decodes
    # the common formats. It is still located for the openai-whisper backend and
    # for exotic containers.

    def _find_ffmpeg_path(self) -> Path:
        exe = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
        local = Path(__file__).parent.resolve() / "ffmpeg" / exe
        if local.is_file():
            return local
        system = shutil.which("ffmpeg")
        return Path(system) if system else Path()

    def _setup_ffmpeg_environment(self) -> None:
        self.ffmpeg_path = self._find_ffmpeg_path()
        if not self.ffmpeg_path.is_file():
            return
        ffmpeg_dir = str(self.ffmpeg_path.parent)
        current = os.environ.get("PATH", "")
        parts = [p for p in current.split(os.pathsep) if p]
        if not any(os.path.normcase(p) == os.path.normcase(ffmpeg_dir) for p in parts):
            os.environ["PATH"] = ffmpeg_dir + os.pathsep + current


def _report_ui_error(root, exc_type, exc_value, exc_tb) -> None:
    """An error inside a Tk callback: Tk keeps running, so log it and say so, once."""
    log_exception("the interface", exc_type, exc_value, exc_tb)
    if getattr(root, "_ui_error_shown", False):
        return
    root._ui_error_shown = True
    root.after(0, lambda: show_error(
        root, "Unexpected error",
        f"{exc_type.__name__}: {exc_value}\n\nLocalScribe may not work properly until it is "
        f"restarted. Details were saved to:\n{LOG_FILE}"))


def _show_fatal_error(exc_value: BaseException) -> None:
    """Last words before closing: a plain Tk box, since the main window may be gone."""
    try:
        from tkinter import messagebox
        box = tk.Tk()
        box.withdraw()
        messagebox.showerror(
            "LocalScribe has to close",
            f"{exc_value.__class__.__name__}: {exc_value}\n\nDetails were saved to:\n{LOG_FILE}")
        box.destroy()
    except Exception:
        pass


def main() -> None:
    try:
        root = DnDCTk()
        root.report_callback_exception = (
            lambda exc_type, exc_value, exc_tb: _report_ui_error(root, exc_type, exc_value, exc_tb))
        LocalScribeApp(root)
        if _previous_run_crashed:
            root.after(800, lambda: show_warning(
                root, "LocalScribe closed unexpectedly",
                "The last time, LocalScribe closed without warning: it crashed, or Windows "
                "ended it (often for lack of memory).\n\nWhatever Python managed to record "
                f"is at the end of the previous session in:\n{LOG_FILE}"))
        root.mainloop()
    except Exception as exc:
        _uncaught_in_main_thread(type(exc), exc, exc.__traceback__)
        _show_fatal_error(exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
