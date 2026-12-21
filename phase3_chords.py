"""Phase 3: a three-part choir that follows chords you choose.

Run:  python phase3_chords.py                    (uses the phase 0 recording)
      python phase3_chords.py path/to/other.wav

In phase 2, the trained model chose the harmony. Here the chords are in charge, and you are
in charge of the chords. In phase 4 and 5, your hand will choose them instead of this file.
"""

import sys
from pathlib import Path

import librosa
import soundfile as sf

from chords import chord_at, chord_notes, choose_note, guess_chords
from harmony_model import key_chances, load_model, note_chances
from phase1_notes import detect_pitch, group_into_notes, name_notes
from phase2_harmony import VOICE_LEVEL, make_version, mix, play, track_expression

DEFAULT_FILE = Path("recordings/my_voice.wav")
CHOIR_FILE = Path("recordings/choir.wav")

# None = guess the chords from your melody. Or write your own, as (start in seconds, chord):
#   CHORDS = [(0, "C")]                         one chord for the whole song
#   CHORDS = [(0, "F"), (3.5, "Bb"), (6, "C7")]
CHORDS = None

SINGER_VOLUME = 0.5  # each of the two singers, compared to you


def suggest_chords(notes):
    """Ask the trained model which notes fit, then find the chords that match."""
    model = load_model()
    melody = [note["midi"] for note in notes]
    chances = note_chances(model, melody, key_chances(model, melody))
    return guess_chords(notes, chances["chord"])


def arrange(notes, chords):
    """Choose what both singers sing on each note you sang. Returns (above, below)."""
    above, below = [], []
    high = low = None
    for note in notes:
        middle = (note["start"] + note["end"]) / 2
        chord = chord_notes(chord_at(middle, chords))

        # The high singer goes first, because it has less room. The low singer takes another
        # note, so that the three of you together make the full chord.
        high = choose_note(note["midi"], chord, 1, previous=high)
        low = choose_note(note["midi"], chord, -1, previous=low, taken=high)
        below.append(low)
        above.append(high)
    return above, below


def main():
    audio_file = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_FILE
    if not audio_file.exists():
        sys.exit(f"Cannot find {audio_file}. Record something first: python phase0_record.py")

    print(f"Tracking the notes in {audio_file}...")
    times, midi = detect_pitch(*librosa.load(audio_file))
    notes = group_into_notes(times, midi)
    if not notes:
        sys.exit("No notes found. Try singing louder, closer to the mic, on a steady 'la'.")
    name_notes(notes)

    chords = CHORDS or suggest_chords(notes)
    print(f"\nChords {'(yours)' if CHORDS else '(guessed)'}:  CHORDS = {chords}\n")

    above, below = arrange(notes, chords)
    print(" start   chord   above   you    below")
    for note, high, low in zip(notes, above, below):
        chord = chord_at((note["start"] + note["end"]) / 2, chords)
        high, you, low = librosa.midi_to_note([high, note["midi"], low])
        print(f"{note['start']:5.2f}s   {chord:<6}  {high:<5}   {you:<5}  {low}")

    voice, sample_rate = librosa.load(audio_file, sr=None)
    voice = librosa.util.normalize(voice) * VOICE_LEVEL
    times, midi = track_expression(voice, sample_rate, notes)

    # Each singer gets their own timing (the seed), so they do not move like one machine.
    high_singer, _ = make_version(voice, sample_rate, times, midi, notes, above, seed=1)
    low_singer, _ = make_version(voice, sample_rate, times, midi, notes, below, seed=2)
    choir = mix(voice, high_singer + low_singer, SINGER_VOLUME)

    CHOIR_FILE.parent.mkdir(exist_ok=True)
    sf.write(CHOIR_FILE, choir, sample_rate)
    print(f"\nSaved {CHOIR_FILE}")
    play("your three-part choir", choir, sample_rate)


if __name__ == "__main__":
    main()
