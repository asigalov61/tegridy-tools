"""Karaoke MIDI Player • Gradio application and bounded render queue."""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import gradio as gr
from engine import MAX_BYTES
from soundfont import get_soundfont

logger = logging.getLogger("karaoke.app")
ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
LOG = os.getenv("KARAOKE_LOG", "INFO").upper()
logging.basicConfig(level=LOG, format="%(asctime)s | %(levelname)s | %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpx2").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("httpcore2").setLevel(logging.WARNING)
TITLE = "Karaoke MIDI Player"
ENCODINGS = {
    "auto",
    "cp1252",
    "cp1251",
    "cp1250",
    "cp1253",
    "cp1254",
    "cp1255",
    "cp1256",
    "shift_jis",
    "gb18030",
    "big5",
    "cp949",
    "utf-8",
}
# Only the audio subdirectory is shared with Gradio. Never serve a user-supplied path.
TEMP = tempfile.TemporaryDirectory(prefix="karaoke-")
PUBLIC = Path(TEMP.name) / "audio"
PUBLIC.mkdir()
POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="synth")
LOCK = threading.Lock()
JOBS = {}
TTL = int(os.getenv("KARAOKE_TTL", "10800"))


def cleanup():
    """Expire old jobs including their private uploads and public WAV files."""
    with LOCK:
        for key, job in list(JOBS.items()):
            if "finished" in job and time.monotonic() - job["finished"] > TTL:
                try:
                    folder = PUBLIC / key
                    if folder.is_dir():
                        for wav in folder.glob("*.wav"):
                            wav.unlink(missing_ok=True)
                        folder.rmdir()
                except PermissionError:  # An open Windows download can keep a handle.
                    continue
                del JOBS[key]


def janitor():
    while True:
        time.sleep(60)
        cleanup()


def run_job(key, data, request):
    """Serialize native renders. Bound parsing and synthesis in a child process."""
    start = time.monotonic()
    private = PUBLIC.parent / (key + ".mid")
    output = PUBLIC.parent / (key + ".wav")
    result = {"error": "The renderer stopped unexpectedly. Check the server log and available RAM."}

    def stage(message):
        with LOCK:
            JOBS[key]["stage"] = message
        logger.info("[%s] %s", key[:6], message)

    try:
        stage("Reading notes and lyrics")
        private.write_bytes(data)
        command = [sys.executable, "-u", str(ROOT / "engine.py")]
        with subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8"
        ) as child:
            try:
                timer = threading.Timer(45, child.kill)
                timer.start()
                print(json.dumps(dict(request, input=str(private))), file=child.stdin, flush=True)
                header = child.stdout.readline().strip()
                timer.cancel()
                if header != "READY":
                    if header:
                        result = json.loads(header)
                    return
                stage("Preparing SoundFont · 528 MiB on first use")
                try:
                    font = get_soundfont()
                except Exception:
                    logger.exception("SoundFont bootstrap failed")
                    result = {
                        "error": "SoundFont unavailable. Check Hugging Face access or set SF2_PATH on the server."
                    }
                    return
                stage("Rendering stereo audio")
                args = json.dumps({"font": str(font), "output": str(output)}) + "\n"
                reply, _ = child.communicate(args, timeout=300)
                if child.returncode == 0 and reply:
                    result = json.loads(reply)
                    if "error" not in result:
                        # The file route derives the download name from the path. Use
                        # an opaque directory and a portable basename for the singer.
                        name = re.sub(r"[^\w -]+", " ", result["title"]).strip()[:45] or "Song"
                        name = " ".join(name.split())
                        folder = PUBLIC / key
                        folder.mkdir()
                        path = output.replace(folder / f"Karaoke - {name}.wav")
                        result["file"] = path.as_posix()
                        result["elapsed"] = round(time.monotonic() - start, 2)
            finally:
                timer.cancel()
                if child.poll() is None:
                    child.kill()
                    child.wait()
    except subprocess.TimeoutExpired:
        result = {"error": "Rendering timed out. Try a shorter excerpt."}
    except Exception:
        logger.exception("Failed render %s", key[:6])
    finally:
        private.unlink(missing_ok=True)
        if "error" in result:
            output.unlink(missing_ok=True)
        logger.info(
            "[%s] %s | %.2f s", key[:6], result.get("error", "Ready"), time.monotonic() - start
        )
        with LOCK:
            JOBS[key].update(result=result, finished=time.monotonic())


def begin_render(payload):
    """Accept MIDI bytes only. Paths and shell arguments are never supplied by clients."""
    try:
        if not isinstance(payload, dict):
            raise TypeError
        encoded = payload.get("data")
        if not isinstance(encoded, str) or len(encoded) > 4 * ((MAX_BYTES + 2) // 3):
            return {"error": "Select a MIDI file up to 2 MiB."}
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) > MAX_BYTES or not raw.startswith(b"MThd"):
            return {"error": "Please choose a standard .mid, .midi or .kar file."}
        shift = int(payload.get("shift", 0))
        muted = sorted(set(map(int, payload.get("muted", []))))
        encoding = payload.get("encoding", "auto")
        if (
            not -12 <= shift <= 12
            or any(c not in range(16) for c in muted)
            or encoding not in ENCODINGS
        ):
            raise ValueError
        request = {
            "filename": str(payload["name"])[:240],
            "shift": shift,
            "muted": muted,
            "encoding": encoding,
        }
    except (ValueError, binascii.Error, TypeError, KeyError, OverflowError):
        return {"error": "Invalid MIDI or mix settings."}
    key = secrets.token_hex(20)
    with LOCK:
        if sum("finished" not in job for job in JOBS.values()) >= 8:
            return {"error": "The render queue is full. Try again in a moment."}
        JOBS[key] = {"stage": "Waiting for the renderer"}
    POOL.submit(run_job, key, raw, request)
    return {"key": key}


def render_status(key):
    """Poll by an unguessable per-render token, including from a proxied Space."""
    with LOCK:
        job = JOBS.get(str(key))
        if job is None:
            return {"error": "This render expired. Open the MIDI again."}
        return job.get("result", {"stage": job["stage"]})


def build_app():
    def read(name):
        return (ROOT / name).read_text(encoding="utf-8")

    with gr.Blocks(title=TITLE, fill_width=True, fill_height=True, analytics_enabled=False) as ui:
        gr.HTML(
            html_template=read("player.html"),
            apply_default_css=False,
            elem_id="karaoke",
            head="<style>" + read("player.css") + "</style>",
            js_on_load=read("player.js").replace("__ASSET_FOLDER__", json.dumps(ASSETS.as_posix())),
            server_functions=[begin_render, render_status],
        )
    return ui


demo = build_app()
if __name__ == "__main__":
    threading.Thread(target=janitor, daemon=True).start()
    demo.launch(
        allowed_paths=[str(ASSETS), str(PUBLIC)],
        footer_links=[],
        inbrowser=os.getenv("KARAOKE_BROWSER") == "1",
        show_error=False,
        ssr_mode=False,
        max_file_size=MAX_BYTES,
        enable_monitoring=False,
        favicon_path=ASSETS / "mark.svg",
    )
