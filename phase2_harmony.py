"""Phase 2: a second singer who follows your song.

Run:  python train_harmony.py                    (once, to train the model)
      python phase2_harmony.py                   (uses the phase 0 recording)
      python phase2_harmony.py path/to/other.wav

How it works:
  1. Track the notes you sang                            (phase 1 does this)
  2. Let the trained model choose the harmony notes      (harmony_model.py does this)
  3. Turn them into a line with your expression on top   (make_harmony_curve)
  4. Make a copy of your voice sing that line            (sing_curve)
  5. Loosen it, like a second singer                     (humanize)
"""

import sys
from pathlib import Path

import librosa
import numpy as np
import parselmouth
import sounddevice as sd
import soundfile as sf

from harmony_model import harmonize, load_model
from phase1_notes import detect_pitch, group_into_notes, name_notes

call = parselmouth.praat.call  # runs a command from Praat, a voice analysis program

DEFAULT_FILE = Path("recordings/my_voice.wav")
HARMONY_FILE = Path("recordings/harmony_only.wav")
MIX_FILE = Path("recordings/harmony_mix.wav")

KEY = None  # None = let the model work it out, or set it yourself, e.g. "C major" or "A minor"
SIDE = "below"  # where the second singer is: "below" or "above" you

GLIDE_SECONDS = 0.08  # how long the harmony takes to slide from one note to the next
LATE_SECONDS = 0.02  # the second singer comes in slightly after you...
WANDER_SECONDS = 0.006  # ...and is never late by exactly the same amount

VOICE_LEVEL = 0.5  # loudest sample of your voice, so quiet recordings are brought up
HARMONY_VOLUME = 0.7  # quieter than you, so the melody stays in front


def pitch_range(notes):
    """Return the lowest and highest Hz to look for, so Praat does not land an octave off."""
    pitches = [note["pitch"] for note in notes]
    return float(librosa.midi_to_hz(min(pitches) - 5)), float(librosa.midi_to_hz(max(pitches) + 7))


def track_expression(voice, sample_rate, notes):
    """Measure your pitch again, 100 times a second, to catch the small movements.

    Phase 1 is good at finding notes, but it rounds the pitch. Those tiny details are a
    big part of what makes a voice sound human.
    """
    lowest, highest = pitch_range(notes)
    sound = parselmouth.Sound(voice.astype(np.float64), sample_rate)
    pitch = sound.to_pitch(time_step=0.01, pitch_floor=lowest, pitch_ceiling=highest)
    hz = pitch.selected_array["frequency"]
    hz[hz == 0] = np.nan  # Praat writes 0 where nobody is singing
    return pitch.xs(), librosa.hz_to_midi(hz)


def make_harmony_curve(times, midi, notes, offset, glide_seconds):
    """Return the pitch the second singer should have at each moment, as MIDI numbers."""
    # The harmony's own melody. It changes note halfway through any gap between yours.
    starts = np.array([note["start"] for note in notes])
    ends = np.array([note["end"] for note in notes])
    changes = (ends[:-1] + starts[1:]) / 2
    harmony = np.array([note["harmony"] for note in notes]) + offset  # in tune with you
    steps = harmony[np.searchsorted(changes, times, side="right")]

    # A moving average turns each sudden step into a short slide.
    width = max(1, round(glide_seconds / (times[1] - times[0])))
    padded = np.pad(steps, (width // 2, width - 1 - width // 2), mode="edge")
    line = np.convolve(padded, np.ones(width) / width, mode="valid")

    # Your expression: how far your voice moves around the centre of each note (vibrato,
    # scoops). It fades out at the edges, where you are already sliding to another note
    # but the second singer may be holding theirs.
    expression = np.zeros(len(times))
    for note in notes:
        inside = (times >= note["start"]) & (times < note["end"])
        to_edge = np.minimum(times - note["start"], note["end"] - times)[inside]
        fade = np.clip(to_edge / 0.05, 0, 1)
        wobble = np.nan_to_num(midi[inside] - note["pitch"])  # no pitch = no wobble
        expression[inside] = np.clip(wobble, -1, 1) * fade

    return line + expression


def sing_curve(voice, sample_rate, times, curve, notes):
    """Make the voice sing the pitches in the curve, keeping your vowels and loudness.

    This uses PSOLA: it cuts the voice into tiny pieces, one per vibration of your vocal
    cords, and changes the spacing between them to change the pitch. The pieces themselves
    do not change, so the shape of your mouth, which makes the vowels, stays the same.
    """
    lowest, highest = pitch_range(notes)
    sound = parselmouth.Sound(voice.astype(np.float64), sample_rate)
    manipulation = call(sound, "To Manipulation", 0.01, lowest, highest)
    harmony_pitch = call("Create PitchTier", "harmony", sound.xmin, sound.xmax)
    for time, pitch in zip(times, curve):
        call(harmony_pitch, "Add point", float(time), float(librosa.midi_to_hz(pitch)))

    call([harmony_pitch, manipulation], "Replace pitch tier")
    return call(manipulation, "Get resynthesis (overlap-add)").values[0]


def humanize(audio, sample_rate, late_seconds, wander_seconds):
    """Let the timing drift a little. Drifting timing also makes the pitch drift slightly."""
    seconds = np.arange(len(audio)) / sample_rate
    random = np.random.default_rng(seed=1)  # a fixed seed gives the same result every run

    # One random delay per second, with a smooth curve drawn through them.
    anchors = np.arange(0, seconds[-1] + 2)
    wander = random.uniform(-wander_seconds, wander_seconds, len(anchors))
    position = seconds % 1
    ease = (1 - np.cos(np.pi * position)) / 2
    second = seconds.astype(int)
    delay = late_seconds + wander[second] * (1 - ease) + wander[second + 1] * ease

    return np.interp(seconds - delay, seconds, audio, left=0)


def mix(voice, harmony, harmony_volume):
    """Play two sounds at once by adding their samples together."""
    mixed = voice + harmony_volume * harmony

    # Adding can push samples past the -1 to 1 limit, which sounds like crackling.
    # If that happens, turn the whole mix down just enough to fit.
    loudest = np.abs(mixed).max()
    if loudest > 1:
        mixed = mixed / loudest
    return mixed


def play(label, audio, sample_rate):
    print(f"Playing: {label}")
    sd.play(audio, sample_rate)
    sd.wait()


def main():
    audio_file = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_FILE
    if not audio_file.exists():
        sys.exit(f"Cannot find {audio_file}. Record something first: python phase0_record.py")

    model = load_model()

    print(f"Tracking the notes in {audio_file}...")
    times, midi = detect_pitch(*librosa.load(audio_file))
    notes = group_into_notes(times, midi)
    if not notes:
        sys.exit("No notes found. Try singing louder, closer to the mic, on a steady 'la'.")
    offset = name_notes(notes)

    melody = [note["midi"] for note in notes]
    harmony_notes, keys = harmonize(model, melody, SIDE, KEY)
    for note, harmony_note in zip(notes, harmony_notes):
        note["harmony"] = harmony_note

    likely = sorted(keys.items(), key=lambda item: -item[1])[:3]
    names = [f"{librosa.midi_to_note(home, octave=False)} {mode} {chance:.0%}" for (home, mode), chance in likely]
    print(f"Key: {', '.join(names)}\n")

    print(" start   you    harmony")
    for note in notes:
        print(f"{note['start']:5.2f}s   {librosa.midi_to_note(note['midi']):<5}  {librosa.midi_to_note(note['harmony'])}")

    # sr=None keeps the recording's own sample rate, for the best sound quality.
    voice, sample_rate = librosa.load(audio_file, sr=None)
    voice = librosa.util.normalize(voice) * VOICE_LEVEL

    times, midi = track_expression(voice, sample_rate, notes)
    curve = make_harmony_curve(times, midi, notes, offset, GLIDE_SECONDS)
    harmony = sing_curve(voice, sample_rate, times, curve, notes)
    harmony = humanize(harmony, sample_rate, LATE_SECONDS, WANDER_SECONDS)
    mixed = mix(voice, harmony, HARMONY_VOLUME)

    HARMONY_FILE.parent.mkdir(exist_ok=True)
    sf.write(HARMONY_FILE, harmony, sample_rate)
    sf.write(MIX_FILE, mixed, sample_rate)
    print(f"\nSaved {HARMONY_FILE} and {MIX_FILE}\n")

    play("you", voice, sample_rate)
    play("the harmony alone", harmony, sample_rate)
    play("both together", mixed, sample_rate)


if __name__ == "__main__":
    main()
