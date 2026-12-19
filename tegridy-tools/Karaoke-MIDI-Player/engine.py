"""Timing, lyric extraction, and a headless MIDI.py → midirenderer worker.

All positions sent to the browser are integer milliseconds from MIDI tick zero.
"""

from __future__ import annotations

import bisect
import io
import json
import logging
import os
import re
import struct
import sys
import time
import unicodedata
import wave
from collections import defaultdict
from pathlib import Path

import MIDI

logger = logging.getLogger("karaoke.engine")
MAX_BYTES = 2 * 1024**2
MAX_SECONDS = int(os.getenv("KARAOKE_MAX_SECONDS", "1200"))
FAMILIES = (
    "Piano",
    "Chromatic percussion",
    "Organ",
    "Guitar",
    "Bass",
    "Strings",
    "Ensemble",
    "Brass",
    "Reed",
    "Pipe",
    "Synth lead",
    "Synth pad",
    "Synth effects",
    "Ethnic",
    "Percussion",
    "Effects",
)
CREDITS = re.compile(
    r"^\s*(?:@|©|\(c\)|copyright\b|karaoke by\b|kar[ -]?maker\b|"
    r"www\.|https?://|sequenced by\b|arranged by\b|midi by\b|sysex\b)",
    re.IGNORECASE,
)


class SongError(ValueError):
    """A message safe to show to the singer."""


def decode(data, encoding="auto"):
    """Prefer UTF-8, then the selected legacy encoding. Preserve word boundaries."""
    if isinstance(data, bytes):
        try:
            data = data.decode("utf-8-sig" if encoding == "auto" else encoding)
        except UnicodeError:
            data = data.decode("cp1252" if encoding == "auto" else encoding, "replace")
    return unicodedata.normalize("NFC", re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(data)))


class Clock:
    """Integrate all tempo events once using integer tick·microsecond units."""

    def __init__(self, division, score):
        tempo = {0: 500000}
        for track in score[1:]:
            for e in track:
                if e[0] == "set_tempo":
                    if not 0 < e[2] <= 0xFFFFFF:
                        raise SongError("Invalid tempo event.")
                    tempo[e[1]] = e[2]
        self.ppq = division
        self.ticks = sorted(tempo)
        self.tempo = [tempo[t] for t in self.ticks]
        self.sums = [0]
        for a, b in zip(self.ticks, self.ticks[1:]):
            self.sums.append(self.sums[-1] + (b - a) * tempo[a])

    def ms(self, tick):
        i = bisect.bisect_right(self.ticks, tick) - 1
        return round((self.sums[i] + (tick - self.ticks[i]) * self.tempo[i]) / (self.ppq * 1000))

    def timeline(self):
        return [
            [self.ms(t), round(60e6 / u, 2), t / self.ppq] for t, u in zip(self.ticks, self.tempo)
        ]


def lyric_lines(events):
    """Turn KAR slashes and FF 05 CR/LF into lines of [ms, exact fragment].

    Keep separate space events. Never add a space between syllables. Break
    unformatted runs at a word boundary, or after a long musical rest.
    """
    marked = any(re.search(r"[\\/\r\n]", s) for _, s in events)
    width = 64 if marked else 42
    lines, line = [], []
    length = 0

    def flush():
        nonlocal line, length
        if line:
            line[-1][1] = line[-1][1].rstrip()
            lines.append(line)
        line, length = [], 0

    for ms, raw in events:
        if CREDITS.match(raw):
            continue
        for bit in re.split(r"([\\/\r\n]+)", raw):
            if not bit:
                continue
            if bit[0] in "\\/\r\n":
                flush()
                continue
            bit = bit.replace("\t", " ")
            if not bit.strip():
                if line and not line[-1][1].endswith(" "):
                    line[-1][1] += " "
                continue
            if line and (
                ms - line[-1][0] > 3600
                or (
                    length + len(bit) > width and (bit.startswith(" ") or line[-1][1].endswith(" "))
                )
                or length > 64
            ):
                flush()
            # Very long phrases may arrive in a single event. Keep the same onset.
            if not line or line[-1][1].endswith(" "):
                bit = bit.lstrip()
            if line and line[-1][0] == ms:
                line[-1][1] += bit
            else:
                line.append([ms, bit[:512]])
            length += len(bit)
    flush()
    return lines


def text_tracks(score, clock, encoding):
    """Rank coherent lyric streams without mixing alternate languages or credits."""
    candidates, tags, titles, track_names = [], [], [], []
    for i, track in enumerate(score[1:]):
        name = ""
        streams = defaultdict(list)
        for e in track:
            kind, tick = e[:2]
            if kind not in {"lyric", "text_event", "track_name", "marker"}:
                continue
            s = decode(e[2], encoding)
            if kind == "track_name" and not name:
                name = s.strip()[:100]
            if i == 0 and tick == 0 and kind in {"marker", "track_name"} and s.strip():
                titles.append(s.strip()[:160])
            if kind in {"lyric", "text_event"} and s:
                if s.startswith("@T") and s[2:].strip():
                    tags.append(s[2:].strip()[:160])
                if not CREDITS.match(s):
                    streams[kind].append((clock.ms(tick), s))
        track_names.append(name)
        for kind, events in streams.items():
            timed = len({t for t, s in events if s.strip(" /\\\r\n")})
            named = bool(re.search(r"word|lyric|karaoke|vocal|sing", name, re.IGNORECASE))
            marked = any(s.startswith(("/", "\\", "\r", "\n")) for t, s in events)
            if kind == "text_event" and not (marked or (named and timed > 1) or timed >= 8):
                continue
            if kind == "text_event" and marked and not named:
                events = [(t, s) for t, s in events if t > 0 or s.startswith(("/", "\\"))]
            lines = lyric_lines(events)
            if not lines:
                continue
            weight = timed * (2 if kind == "lyric" else 1) * (1.5 if named or marked else 1)
            candidates.append((weight, {"label": f"{i + 1} · {name or kind}", "lines": lines}))
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    return [c[1] for c in candidates[:8]], tags, titles, track_names


def title_info(filename, tags, titles):
    stem = Path(filename).stem.replace("_", " ").strip()
    stem = re.sub(r"\s*\(\d+\)$", "", stem)
    title = tags[0] if tags else stem
    artist = tags[1] if len(tags) > 1 else ""
    if not tags:
        for label in titles:
            a, sep, b = label.partition(" - ")
            if sep and a.casefold() == stem.casefold():
                title, artist = a, b
                break
            if sep and b.casefold() == stem.casefold():
                title, artist = b, a
                break
            if label.casefold() == stem.casefold():
                title = label
    return (title or "Untitled")[:160], artist[:120]


def read_song(data):
    """Check SMF framing before decoding with Peter Billam's MIDI.py."""
    if len(data) > MAX_BYTES:
        raise SongError("This file exceeds the 2 MiB MIDI limit.")
    if len(data) < 22 or data[:8] != b"MThd\x00\x00\x00\x06":
        raise SongError("Select a standard MIDI or KAR file with a MIDI header.")
    fmt, count, division = struct.unpack_from(">HHH", data, 8)
    if fmt not in (0, 1) or not 0 < division < 32768:
        raise SongError("Use MIDI format 0 or 1 with ticks per quarter note (PPQ).")
    if not 1 <= count <= 512:
        raise SongError("Unsupported number of MIDI tracks.")
    pos = 14
    for _ in range(count):
        if data[pos : pos + 4] != b"MTrk" or pos + 8 > len(data):
            raise SongError("Missing MIDI track header.")
        pos += 8 + int.from_bytes(data[pos + 4 : pos + 8], "big")
        if pos > len(data):
            raise SongError("The file ends partway through a MIDI track.")
    try:
        opus = MIDI.midi2opus(data[:pos])
        if sum(map(len, opus[1:])) > 300000:
            raise SongError("More than 300,000 MIDI events. Please split this piece.")
        return opus, MIDI.opus2score(opus)
    except SongError:
        raise
    except Exception as exc:
        raise SongError("The MIDI events could not be decoded.") from exc


def analyse(data, filename, shift=0, muted=(), encoding="auto"):
    """Return a browser score and a playback-only SMF on a shared timebase."""
    opus, score = read_song(data)
    clock = Clock(score[0], score)
    end_tick = max(sum(e[1] for e in tr) for tr in opus[1:])
    duration = clock.ms(end_tick)
    if not 0 < duration <= MAX_SECONDS * 1000:
        raise SongError(f"Song length must be between zero and {MAX_SECONDS} seconds.")
    vocals, tags, titles, names = text_tracks(score, clock, encoding)
    title, artist = title_info(filename, tags, titles)
    notes, channels, programs = [], {}, {}
    for i, track in enumerate(score[1:]):
        for e in track:
            if e[0] == "patch_change":
                programs.setdefault(e[2], e[3])
            if e[0] != "note":
                continue
            _, tick, dur, ch, pitch, vel = e
            if not 0 <= pitch <= 127 or not 1 <= vel <= 127:
                raise SongError("Invalid note data.")
            if ch != 9:
                pitch = min(127, max(0, pitch + shift))
            start = clock.ms(tick)
            notes.append([start, max(1, clock.ms(tick + dur) - start), pitch, ch, vel])
            entry = channels.setdefault(ch, {"id": ch, "name": names[i], "count": 0})
            entry["count"] += 1
    if not notes:
        raise SongError("This MIDI contains no playable notes.")
    if len(notes) > 120000:
        raise SongError("More than 120,000 notes. Please split this piece.")
    if not set(channels).difference(muted):
        raise SongError("Leave at least one channel audible.")
    for ch, entry in channels.items():
        family = "Drums" if ch == 9 else FAMILIES[min(127, programs.get(ch, 0)) // 8]
        if not entry["name"] or len(channels) > 1 and len(opus) == 2:
            entry["name"] = family
        entry["guide"] = bool(
            ch != 9
            and re.search(
                r"^(?:lead )?(?:vox|vocals?|voice|melody|guide)\b", entry["name"], re.IGNORECASE
            )
        )
    notes.sort()
    meta = {
        "title": title,
        "artist": artist,
        "notes": notes,
        "vocals": vocals,
        "duration": duration,
        "channels": [channels[k] for k in sorted(channels)],
        "tempos": clock.timeline(),
        "muted": list(muted),
        "shift": shift,
        "encoding": encoding,
        "ppq": opus[0],
    }
    # MIDI.py handles both directions. Rebuild channel messages only, avoiding
    # vendor-specific meta events in the native synthesizer. Flatten to a
    # constant 1 ms/tick clock after integrating every original tempo change.
    events = []
    for track in opus[1:]:
        tick = 0
        for kind, delta, *args in track:
            tick += delta
            if kind not in MIDI.MIDI_events or args[0] in muted:
                continue
            if args[0] != 9 and kind in {"note_on", "note_off", "key_after_touch"}:
                args[1] = min(127, max(0, args[1] + shift))
            events.append([kind, clock.ms(tick), *args])
    events.sort(key=lambda e: e[1])
    track = [["set_tempo", 0, 1000000]]
    last = 0
    for e in events:
        now = e[1]
        e[1] -= last
        track.append(e)
        last = now
    for ch in channels:
        track.extend(
            [["control_change", duration - last, ch, 64, 0], ["control_change", 0, ch, 123, 0]]
        )
        last = duration
    track.append(["end_track", 1600])
    return meta, MIDI.opus2midi([1000, track])


def render(midi, sf_path, output):
    """Synthesize a stereo PCM WAV. The worker process releases native memory on exit."""
    import midirenderer
    from tqdm import tqdm

    start = time.perf_counter()
    logger.info("Loading SoundFont from %s", sf_path)
    with tqdm(total=2, desc="MIDI to WAV", unit="stage", disable=not sys.stderr.isatty()) as bar:
        sf = Path(sf_path).read_bytes()
        bar.update()
        audio = midirenderer.render_wave_from(sf, midi)
        bar.update()
    with wave.open(io.BytesIO(audio)) as wav:
        seconds = wav.getnframes() / wav.getframerate()
        logger.info(
            "WAV %.3f s | %d Hz | %d ch | %.1f MiB | %.2f s elapsed",
            seconds,
            wav.getframerate(),
            wav.getnchannels(),
            len(audio) / 2**20,
            time.perf_counter() - start,
        )
    # One gain for both channels and the whole performance, with 1.5 dB of
    # headroom. Process in chunks to bound peak RAM without changing dynamics.
    import numpy as np

    with wave.open(io.BytesIO(audio)) as source, wave.open(str(output), "wb") as target:
        target.setparams(source.getparams())
        pcm = np.frombuffer(source.readframes(source.getnframes()), "<i2")
        peak = max(int(pcm.max()), -int(pcm.min()), 1)
        gain = min(4.0, 27570 / peak)
        logger.info("Stereo peak adjustment %+.2f dB", 20 * np.log10(gain))
        for off in range(0, pcm.size, 2**20):
            block = pcm[off : off + 2**20].astype("float32")
            target.writeframesraw(np.rint(block * gain).astype("<i2").tobytes())
    return round(seconds * 1000)


def worker():
    """A two-step pipe lets the server skip SoundFont setup on bad files."""
    logging.basicConfig(
        level=os.environ.get("KARAOKE_LOG", "INFO").upper(),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    request = json.loads(sys.stdin.readline())
    try:
        meta, midi = analyse(Path(request.pop("input")).read_bytes(), **request)
        logger.info(
            "%d notes | %d channels | %d lyric streams | %d tempo points",
            len(meta["notes"]),
            len(meta["channels"]),
            len(meta["vocals"]),
            len(meta["tempos"]),
        )
        logger.debug(
            "PPQ %d | duration %.3f s | lyric lines %s | channels %s | mute %s | key %+d",
            meta["ppq"],
            meta["duration"] / 1000,
            [len(v["lines"]) for v in meta["vocals"]],
            [(c["id"] + 1, c["count"]) for c in meta["channels"]],
            [i + 1 for i in meta["muted"]],
            meta["shift"],
        )
        print("READY", flush=True)
        task = json.loads(sys.stdin.readline())
        meta["duration"] = render(midi, task["font"], task["output"])
        print(json.dumps(meta, ensure_ascii=True), flush=True)
    except SongError as exc:
        print(json.dumps({"error": str(exc)}), flush=True)
    except Exception:
        logger.exception("Worker failed")
        print(
            json.dumps({"error": "Rendering failed. See the server log for details."}), flush=True
        )


if __name__ == "__main__":
    worker()
