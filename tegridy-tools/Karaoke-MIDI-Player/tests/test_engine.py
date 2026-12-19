"""Public regression fixtures generated with MIDI.py. No external songs needed."""

import json
import os
import tempfile
import unittest
import wave
from pathlib import Path

import engine
import MIDI


def make_song():
    # Change tempo on a different track, mid-note. Times after beat one
    # are 1 second per beat, even in the text and percussion tracks.
    return MIDI.opus2midi(
        [
            480,
            [["set_tempo", 0, 500000], ["set_tempo", 480, 1000000]],
            [
                ["track_name", 0, b"Words"],
                ["text_event", 0, b"@TBlue Hour"],
                ["text_event", 0, b"@TStar Choir"],
                ["text_event", 0, b"@LENGL"],
                ["text_event", 0, b"\\Bri"],
                ["text_event", 240, b"ght"],
                ["text_event", 240, b" eyes"],
                ["text_event", 480, b"/Go"],
            ],
            [
                ["track_name", 0, b"Voice"],
                ["patch_change", 0, 0, 73],
                ["note_on", 0, 0, 60, 90],
                ["note_off", 960, 0, 60, 0],
            ],
            [["note_on", 480, 9, 36, 86], ["note_off", 120, 9, 36, 0]],
        ]
    )


class EngineTests(unittest.TestCase):
    def test_tempo_map_and_kar(self):
        m, midi = engine.analyse(make_song(), "file.kar")
        self.assertEqual((m["title"], m["artist"]), ("Blue Hour", "Star Choir"))
        self.assertEqual(m["tempos"], [[0, 120, 0], [500, 60, 1]])
        self.assertEqual(
            m["vocals"][0]["lines"], [[[0, "Bri"], [250, "ght"], [500, " eyes"]], [[1500, "Go"]]]
        )
        self.assertTrue(m["channels"][0]["guide"])
        self.assertEqual(m["notes"], [[0, 1500, 60, 0, 90], [500, 250, 36, 9, 86]])
        rendered = MIDI.midi2score(midi)
        self.assertEqual(rendered[0], 1000)
        self.assertEqual(
            [e[1:] for e in rendered[1] if e[0] == "note" and e[3] == 0], [[0, 1500, 0, 60, 90]]
        )

    def test_transpose_keeps_drums(self):
        m, midi = engine.analyse(make_song(), "file.mid", shift=-3)
        self.assertEqual([e[2] for e in m["notes"]], [57, 36])
        self.assertEqual(sorted(e[4] for e in MIDI.midi2score(midi)[1] if e[0] == "note"), [36, 57])

    def test_mute_keeps_lyrics_and_timeline(self):
        m, midi = engine.analyse(make_song(), "file.mid", muted=[0])
        self.assertEqual(m["duration"], 1500)
        self.assertEqual(m["vocals"][0]["lines"][-1][0][0], 1500)
        self.assertEqual([e[3] for e in MIDI.midi2score(midi)[1] if e[0] == "note"], [9])
        with self.assertRaises(engine.SongError):
            engine.analyse(make_song(), "file.mid", muted=[0, 9])

    def test_credits_and_spaces(self):
        raw = [
            (0, "(C) KarMaker"),
            (1, "/Star"),
            (12, " "),
            (21, "light "),
            (45, "is "),
            (52, "blue"),
            (73, "\r"),
            (80, "Sil"),
            (90, "ver "),
            (92, "sky"),
            (95, "\n"),
        ]
        self.assertEqual(
            engine.lyric_lines(raw),
            [
                [[1, "Star "], [21, "light "], [45, "is "], [52, "blue"]],
                [[80, "Sil"], [90, "ver "], [92, "sky"]],
            ],
        )

    def test_legacy_encoding(self):
        self.assertEqual(engine.decode("Небо".encode("cp1251"), "cp1251"), "Небо")
        self.assertEqual(engine.decode("café".encode("cp1252")), "café")
        self.assertEqual(engine.decode("銀河".encode()), "銀河")

    def test_instrumental_format_zero(self):
        raw = MIDI.score2midi(
            [120, [["text_event", 0, b"General MIDI"], ["note", 0, 240, 0, 64, 72]]]
        )
        m, _ = engine.analyse(raw, "untitled.mid")
        self.assertEqual(m["vocals"], [])
        self.assertEqual(m["duration"], 1000)

    def test_invalid_files(self):
        data = make_song()
        for bad in [
            b"",
            data[:24],
            data[:8] + b"\x00\x02" + data[10:],
            data[:12] + b"\x80\x00" + data[14:],
            data[:12] + b"\x00\x00" + data[14:],
            b"X" * (engine.MAX_BYTES + 1),
        ]:
            with self.assertRaises(engine.SongError):
                engine.analyse(bad, "file.mid")

    def test_demo_consistency(self):
        assets = Path(__file__).resolve().parents[1] / "assets"
        m, _ = engine.analyse((assets / "orbit.mid").read_bytes(), "orbit.mid")
        cached = json.loads((assets / "orbit.json").read_text())
        for k in ("notes", "vocals", "channels", "tempos", "title", "artist"):
            self.assertEqual(m[k], cached[k], k)

    @unittest.skipUnless(
        os.getenv("TEST_RENDER"), "Set TEST_RENDER=1 to synthesize with the SoundFont"
    )
    def test_render(self):
        from soundfont import get_soundfont

        _, midi = engine.analyse(make_song(), "test.kar")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.wav"
            duration = engine.render(midi, get_soundfont(), path)
            self.assertLess(abs(duration - 3100), 3)
            with wave.open(str(path)) as f:
                self.assertEqual(
                    (f.getframerate(), f.getnchannels(), f.getsampwidth()), (48000, 2, 2)
                )
                self.assertTrue(any(f.readframes(24000)))


if __name__ == "__main__":
    unittest.main()
