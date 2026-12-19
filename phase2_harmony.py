"""Phase 2: add one harmony voice, always the same distance above you.

Run:  python phase2_harmony.py                    (uses the phase 0 recording)
      python phase2_harmony.py path/to/other.wav
"""

import sys
from pathlib import Path

import librosa
import numpy as np
import sounddevice as sd
import soundfile as sf

DEFAULT_FILE = Path("recordings/my_voice.wav")
HARMONY_FILE = Path("recordings/harmony_only.wav")
MIX_FILE = Path("recordings/harmony_mix.wav")

SEMITONES = 4  # how far to shift: 4 = major third up, 7 = fifth up, -12 = octave down
VOICE_LEVEL = 0.5  # loudest sample of your voice, so quiet recordings are brought up
HARMONY_VOLUME = 0.7  # quieter than you, so the melody stays in front


def make_harmony(voice, sample_rate, semitones):
    """Return a copy of the voice, moved up or down but with the same length."""
    return librosa.effects.pitch_shift(voice, sr=sample_rate, n_steps=semitones)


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

    # sr=None keeps the recording's own sample rate, for the best sound quality.
    voice, sample_rate = librosa.load(audio_file, sr=None)
    voice = librosa.util.normalize(voice) * VOICE_LEVEL

    print(f"Shifting your voice by {SEMITONES:+} semitones...")
    harmony = make_harmony(voice, sample_rate, SEMITONES)
    mixed = mix(voice, harmony, HARMONY_VOLUME)

    HARMONY_FILE.parent.mkdir(exist_ok=True)
    sf.write(HARMONY_FILE, harmony, sample_rate)
    sf.write(MIX_FILE, mixed, sample_rate)
    print(f"Saved {HARMONY_FILE} and {MIX_FILE}\n")

    play("you", voice, sample_rate)
    play("the harmony alone", harmony, sample_rate)
    play("both together", mixed, sample_rate)


if __name__ == "__main__":
    main()
