# Karaoke MIDI Player

Sing along with a MIDI arrangement, follow the syllables, and watch the score scroll across a Galaxy night sky. The original demo **Orbit of Our Own** plays immediately. It includes a melody guide, grand piano, electric bass, strings, nylon guitar and drums.

![Karaoke MIDI Player](./artwork/Karaoke_MIDI_Player.webp)

## Demo

[Self-Contained HTML](https://htmlpreview.github.io/?https://github.com/asigalov61/tegridy-tools/blob/main/tegridy-tools/Karaoke-MIDI-Player/demo/Orbit_of_Our_Own.html)

[Hugging Face Gradio Space](https://huggingface.co/spaces/projectlosangeles/Karaoke-MIDI-Player)

## Start the player

Use 64-bit Python 3.12. Extract the entire project first. Keep the assets folder beside the Python files.

- **Windows** — Double-click `Start_Windows.bat`. The launcher creates a local virtual environment, installs the dependencies and opens the browser.
- **macOS or Linux** — Run `bash start.sh` from this directory. On Debian or Ubuntu, install `python3-venv` and `libopus0` if missing.
- **Existing Python environment** — Run the two commands below. Open the local URL printed by Gradio, usually [127.0.0.1:7860](http://127.0.0.1:7860).

```bash
python -m pip install -r requirements.txt
python app.py
```

The first custom render downloads [SGM-v2.01-YamahaGrand-Guit-Bass-v2.7.sf2](https://huggingface.co/datasets/projectlosangeles/soundfonts4u/blob/main/SGM-v2.01-YamahaGrand-Guit-Bass-v2.7.sf2) from the projectlosangeles/soundfonts4u dataset. The download is 553,961,496 bytes (528.3 MiB). The app checks the exact revision and SHA-256, then reuses the Hugging Face cache. Run `python soundfont.py` to prefetch and verify it. Set `SF2_PATH` to an existing binary SF2 for fully local rendering.

## Sing and practice

1. Press **Play** to try the demo. Choose **Open MIDI** or drag in one or more .mid, .midi or .kar files. On narrow screens the upload arrow opens the file picker.
2. Tap a lyric to seek to its first syllable. The speech bubble opens the entire lyric sheet. If multiple timed tracks exist, choose one at the top. Long instrumental breaks show a countdown and a shortcut to just before the next entrance.
3. Click or drag on the piano roll to seek. The mouse wheel and −/+ buttons zoom in time. Click the zoom value to reset. The channel menu filters the drawing only. Collapse **Piano roll** for a bigger lyric stage.
4. Open **Mixer** to mute channels or transpose by up to one octave. **Mute guide** appears for recognized melody track names. Review the selected channel before applying. Channel 10 percussion keeps its original pitches. **Apply & render** returns to the same playback position. On a phone, use the mixer icon at the right of the roll toolbar.
5. Open the speed control to practice at 0.5×–2× with pitch preservation in supported browsers. Set A and B while listening to repeat a section. Seek outside the loop to clear it. The repeat icon loops the whole song.
6. **Player settings** includes system, light and dark themes, text size, star effects, queue behavior, full screen and ±3 seconds of lyric delay. Increase the delay if syllables light up too early. The sky stays dark for legibility in both themes.
7. The download arrow saves the rendered stereo WAV, or the MP3 for the bundled demo. Volume, playback speed and loop points affect listening only. The queue icon lets you add songs or return to the demo.

Your preferences are stored in this browser. A page reload clears the queue. On some phones, use the physical volume buttons. If an embedded browser prevents full screen, open the direct app URL. A mobile browser may require a tap to start the next song.

| Key | Action |
| --- | --- |
| Space | Play or pause |
| ← / → | Seek five seconds |
| ↑ / ↓ | Restart or move between lines, or seek ten seconds in an instrumental |
| [ / ] | Set section start or end |
| Backspace | Clear section |
| L / P | Open lyrics or toggle the piano roll |
| F / M / R | Full screen, mute or repeat |
| O / ? / Esc | Open a file, show shortcuts or close the panel |

## Run on a phone or a Space

A phone only needs a browser. Run the Python process on a computer or on a Hugging Face Gradio Space. For a private LAN, set the standard Gradio variable `GRADIO_SERVER_NAME` to `0.0.0.0` before launch and use the computer's LAN address on the phone. This exposes the unauthenticated app on reachable interfaces. Use a trusted network and keep the default loopback binding when remote access is unnecessary.

For Spaces, place **the contents of this folder** at the repository root, including this README, requirements.txt, packages.txt and assets. Use one CPU application process. No GPU is required. Allow several GB of free RAM, temporary disk for WAV output (about 11 MiB per minute) and storage for the SF2. For persistent caching, point `HF_HOME` at a writable persistent volume. The first render after an ephemeral restart can download the font again.

## Processing and limits

- Peter Billam's **MIDI.py** decodes Standard MIDI formats 0 and 1 with PPQ timing. Type 2, SMPTE time division, RIFF-wrapped RMID and non-MIDI karaoke containers are outside this build.
- The engine integrates tempo changes from all tracks, converts onsets and endpoints independently and rebuilds a playback SMF at 1 ms per tick. It preserves MIDI channel events, including controllers and pitch bends, and omits device-specific SysEx and vendor metadata from synthesis. A 1.6-second release tail follows the final event.
- [midirenderer](https://github.com/ryzhakar/midirenderer) renders 48 kHz stereo 16-bit PCM. One gain adjustment for the entire song targets −1.5 dBFS peak with up to 4× amplification. No external synthesizer or FFmpeg is required at runtime.
- Actual FF 05 lyrics and timed FF 01 karaoke text drive the stage. Slash, backslash, CR/LF, @T tags, empty events and syllable spaces are handled. Auto decoding tries UTF-8 and Windows-1252. Other encodings can be selected in Mixer. Track selection and credit detection are heuristic. The highlight starts at each event and interpolates through its text. MIDI alone supplies no recorded singing or automatic lyric transcription.
- Gradio hosts the HTML component and Python render functions. The browser reads the same audio element's current time for the lyric wipe, tempo, playhead and position. It draws only the visible notes. The roll reflects key durations, without extending bars for pedal resonance.
- Each upload accepts up to 2 MiB, 512 tracks, 300,000 events and 120,000 notes. Default duration is 20 minutes. Adjust `KARAOKE_MAX_SECONDS` for larger arrangements after checking host memory. The server uses one isolated worker at a time, with up to eight outstanding requests, a 45-second parse limit and a five-minute synthesis timeout.
- Uploads go to the server when a song is selected. The input file is removed after the job. Rendered audio and score data expire after three hours by default. Set `KARAOKE_TTL` in seconds. Anyone with the temporary audio URL can access it while it exists. Closing the progress notice dismisses the request in the browser, and an active server job can finish. Use access controls and rate limits for an internet-facing deployment.
- Set `KARAOKE_LOG=DEBUG` for PPQ, per-channel counts, muted channels, transposition and lyric diagnostics. INFO logs include render time, sample rate, size and gain. Interactive terminals display tqdm progress for SoundFont verification and render stages.

## Tests

Run from the project directory.

```bash
python -m unittest discover -s tests -v
```

For the optional synthesis test, set `TEST_RENDER=1` before the command. In PowerShell, run `$env:TEST_RENDER="1"` first. The remaining tests need no SoundFont or external songs.

## Credits and assets
- [OpenAI's Astra 6.3 AI Model](https://chatgpt.com/) for complete app codebase and magnificent artwork presented here without any modifications.
- [Peter Billam's MIDI.py](https://github.com/asigalov61/tegridy-tools/blob/main/tegridy-tools/MIDI.py), version 6.7, bundled unchanged from Tegridy Tools. The upstream repository license accompanies the module in LICENSE-Tegridy.txt.
- [Arthur Ryzhak's midirenderer](https://github.com/ryzhakar/midirenderer), [Gradio](https://github.com/gradio-app/gradio), [Project Los Angeles SoundFonts](https://huggingface.co/datasets/projectlosangeles/soundfonts4u) and the [reference player](https://huggingface.co/spaces/projectlosangeles/midi-karaoke/blob/main/app.py).
- Plus Jakarta Sans is bundled under the SIL Open Font License in assets/OFL.txt. The original Galaxy backdrop, vector mark and demo performance are included locally. The demo MIDI, matching timing JSON and pre-rendered MP3 live in assets. The user test songs and SoundFont binary are excluded.

## Project Los Angeles
## Tegridy Code 2026
