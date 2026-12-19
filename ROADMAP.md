# The Muse

You sing the melody into a mic. A camera watches your hands. The system turns your voice into a small choir, using your own voice, on the chord you show with your hand.

## 1. Flowchart

Mermaid version (renders in VS Code with a Markdown preview that supports Mermaid, and on GitHub):

```mermaid
flowchart LR
    MIC[Microphone<br/>you sing the melody] --> PITCH[Pitch detection<br/>pYIN / aubio]
    PITCH --> NOTE[Melody note<br/>Hz to note, e.g. A4]

    CAM[Camera<br/>you show hand signs] --> HAND[Hand tracking<br/>MediaPipe + OpenCV]
    HAND --> CHORD[Chord<br/>fingers up = which chord]

    NOTE --> CHOOSER{{Harmony chooser<br/>your music rules}}
    CHORD --> CHOOSER

    MIC -. raw live voice .-> SHIFT
    CHOOSER -- semitone shifts --> SHIFT[Pitch shifter<br/>Rubber Band, 1 copy per voice]
    SHIFT --> MIX[Mix and play<br/>headphones]

    CAM -. optional .-> FACE[Face tracking<br/>mouth, head tilt]
    FACE -. volume, pan, on/off .-> MIX
```

Plain-text version:

```
Microphone --> Pitch detection --> Melody note --+
    |                                            v
    |                                     Harmony chooser --> Pitch shifter --> Mix and play
    |                                            ^                ^                 ^
Camera --> Hand tracking --> Chord --------------+                |                 |
    |                                                             |                 |
    |    (raw live voice goes straight to the shifter) -----------+                 |
    +--> (optional) Face tracking ---- volume, pan, on/off -------------------------+
```

## 2. Example: one moment flowing through

| Step | What happens | Example |
|---|---|---|
| 1 | Mic hears you; pitch detector says the note | You sing **G4** |
| 2 | Camera sees 1 finger up; hand code says chord | Chord = **C major** (C, E, G) |
| 3 | Chooser picks chord notes near your melody, usually above it | Voice 2 = **C5** (+5 semitones), Voice 3 = **E5** (+9) |
| 4 | Shifter makes copies of your raw voice by those amounts | Two shifted copies + the original |
| 5 | Mixer blends all three and plays them | A three-part choir, all you |

## 3. Roadmap

Each phase works on its own. Do not start the next phase until the "Done when" line is true.

### Phase 0: Setup and hear yourself
Goal: Python can record from your mic and play sound back.
- [ ] Install Python 3 and make a virtual environment
- [ ] Install `numpy`, `sounddevice`, `soundfile`, `librosa`
- [ ] Record 5 seconds of singing, save it as a .wav, play it back

Learn: audio is a list of numbers (samples); sample rate (e.g. 44100 per second).
**Done when:** you can record and replay a clip from a script.

### Phase 1: Find the note you are singing (offline)
Goal: turn a recorded clip into a list of notes over time.
- [ ] Run `librosa.pyin` on your clip to get pitch in Hz
- [ ] Convert Hz to a MIDI number, then a note name (`librosa.hz_to_note`)
- [ ] Plot pitch against time and check it matches what you sang

Learn: MIDI numbers (60 = middle C; 1 semitone = 1 step). Common mistakes: octave jumps, silence read as a note.
**Done when:** the printed notes match your singing for a simple tune like "Happy Birthday".

### Phase 2: One fixed harmony (offline)
Goal: hear your first harmony, with a fixed shift and no rules yet.
- [ ] Shift your clip up 4 semitones (a major third) with `pyrubberband` or `librosa.effects.pitch_shift`
- [ ] Add it to the original and play both together

Learn: intervals (3 or 4 semitones = a third, 7 = a fifth); why one fixed shift sounds wrong on some notes (it ignores the key).
**Done when:** you can hear your voice singing with a copy of itself above it.

### Phase 3: Smart harmony: pick notes from a chord (offline)
Goal: the musical brain. This is the part that is truly yours.
- [ ] Hard-code a chord, e.g. C major = C, E, G
- [ ] For each melody note, find the nearest chord notes above it
- [ ] Compute the semitone gap and shift each note segment by that gap
- [ ] Write a chord lookup: a dictionary of chord name to note numbers

Learn: chords are stacked notes (triads: root, third, fifth); pitch classes wrap every 12 semitones; `music21` can help check your chord and scale tables.
**Done when:** a clip sung over a fixed chord gives a 3-part harmony that sounds like it belongs.

### Phase 4: Camera alone: hand signs become chords
Goal: make the vision half work separately, with no audio.
- [ ] Open the webcam with OpenCV and show the video
- [ ] Add MediaPipe Hands and draw the 21 tracked points
- [ ] Count raised fingers (compare fingertip to knuckle height)
- [ ] Show the chord name on screen, e.g. 1 finger = C, 2 = F, 3 = G, 4 = Am
- [ ] Smooth it: only change chord after the same count holds for about 5 frames

Learn: pretrained ML (you use the model, you do not train it); frames per second; why jittery detection needs smoothing.
**Done when:** the on-screen chord changes reliably with your hand and does not flicker.

### Phase 5: Go live: join audio and camera
Goal: the hardest step. Everything now happens in real time.
- [ ] Wear headphones, or the mic will pick up the speakers and howl
- [ ] Use a `sounddevice` stream that processes small blocks (e.g. 512 to 1024 samples)
- [ ] Run the camera in its own thread and store the current chord in a shared variable; the audio side just reads it
- [ ] Use a fast pitch method here (e.g. aubio's pitch detector); pYIN is too slow for live
- [ ] Measure delay and aim for under about 40 ms; move the audio part to Pure Data or SuperCollider if Python is too slow

Learn: latency, buffer size, threads. Never block the audio callback (no heavy work, no printing).
**Done when:** you sing, show a chord, and hear the harmony in headphones without a distracting delay.

### Phase 6: Extras and polish
Add these one at a time, easiest first. Each is optional.
- [ ] Hand height sets harmony volume
- [ ] Mouth openness gates the harmony (only on while you sing)
- [ ] Head tilt pans voices left and right
- [ ] Small formant shifts so the copies sound like different singers
- [ ] Choice of 2, 3 or 4 voices

Only if it still sounds fake:
- CREPE: a more robust neural pitch tracker
- DDSP or an RVC-style model trained on your own singing
- Auto key detection (Krumhansl-Schmuckler, not ML)

**Done when:** it is fun to perform with.

## 4. Do you need AI?

| Part | Needs ML? | Note |
|---|---|---|
| Pitch detection | No | Signal processing (YIN, pYIN) |
| Choosing harmony notes | No | Music rules you write |
| Pitch shifting your voice | No | Rubber Band, PSOLA |
| Hand and face tracking | Yes, ready-made | MediaPipe; nothing to train |
| Making copies sound more natural | Optional, later | DDSP or RVC trained on your voice |
| Reinforcement learning | No | Not needed anywhere here |

## 5. Watch out for

- **Headphones.** Without them, the mic hears the harmony and feeds back.
- **Big shifts sound fake.** Keep harmonies within about an octave of your voice, and try small formant changes.
- **Octave errors.** Pitch detectors sometimes jump an octave. Ignore notes that leap suddenly, and ignore silence.
- **Check library versions.** MediaPipe supports only some Python versions, so check its install page before choosing yours.
- **Test each phase alone.** If something breaks in phase 5, you will know the parts already work separately.
