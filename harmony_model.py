"""The harmony model: given a melody, what would a high and a low second singer sing?

train_harmony.py teaches the model. phase2_harmony.py uses it on your singing.

Notes are MIDI numbers (60 = middle C). To the model, a note is its distance from the
home note of the song, from 0 to 11. That way it learns "a note 2 above home" once,
instead of learning it separately for all 12 keys.

The two singers have their own parts, learned from two different voices in real songs:
  below   the alto: deep and steady, it holds notes while you move
  above   the tenor, sung an octave higher: it follows the shape of your melody
"""

from pathlib import Path

import joblib
import librosa
import numpy as np

MODEL_FILE = Path("models/harmony_model.joblib")

MODES = ["major", "minor"]

NOTES_AROUND = 4  # how many notes before and after the model looks at: this is the context
NOTHING = 12  # stands for "no note here", before the song starts or after it ends

# How far each singer may be from you, in semitones. The high singer stays close: in 50 songs
# rated by ear, high harmonies that went far above the melody were the ones that sounded wrong.
ABOVE = range(3, 6)  # 3, 4 or 5 above you
BELOW = range(-9, -2)  # 9 to 3 below you

MOVE_COST = 0.15  # higher = calmer lines that jump around less
PART_WEIGHT = 0.5  # how much to follow the singer's usual part, next to "does it fit the chord"
SAME_NOTE_COST = 1.0  # higher = the two singers are more different from each other


def describe(melody, home, mode):
    """Turn each note and its neighbours into a row of 0s and 1s that a network can read."""
    steps = [(note - home) % 12 for note in melody]
    padded = [NOTHING] * NOTES_AROUND + steps + [NOTHING] * NOTES_AROUND

    rows = []
    for i in range(len(melody)):
        window = padded[i : i + 2 * NOTES_AROUND + 1]
        # One group of 13 numbers per neighbour, all 0 except a 1 at the note it is.
        rows.append(np.append(np.eye(13)[window].flatten(), mode == "major"))
    return np.array(rows)


def key_chances(model, melody):
    """Return how likely each of the 24 keys is, e.g. {(0, "major"): 0.7, ...}."""
    scores = {}
    for mode in MODES:
        for home in range(12):
            steps = [(note - home) % 12 for note in melody]
            # How usual is every move in this melody, if this were the key?
            moves = model["melody_moves"][mode][steps[:-1], steps[1:]]
            first = model["melody_notes"][mode][steps[0]]
            scores[home, mode] = np.log(first) + np.log(moves).sum()

    best = max(scores.values())
    chances = {key: np.exp(score - best) for key, score in scores.items()}
    total = sum(chances.values())
    return {key: chance / total for key, chance in chances.items()}


def note_chances(model, melody, keys):
    """For each melody note, return three rows of 12 chances, one for each of C, C#, D, ...

    "chord": would this note fit the chord?  "alto", "tenor": would that singer sing it?

    If the key is unclear, every likely key gets a vote. Notes that work in all of them
    win, so a wrong guess about the key does not turn into a wrong note.
    """
    chances = {"chord": 0, "alto": 0, "tenor": 0}
    for (home, mode), key_chance in keys.items():
        if key_chance > 0.01:
            answers = model["network"].predict_proba(describe(melody, home, mode))
            # The network gives 36 answers per note: 12 for the chord, 12 for each singer.
            for name, part in zip(chances, np.split(answers, 3, axis=1)):
                chances[name] += key_chance * np.roll(part, home, axis=1)  # from steps back to notes
    return chances


def choose_line(melody, chord, part, distances, avoid=None):
    """Pick the harmony line that fits best as a whole, not one note at a time.

    This is the Viterbi algorithm: for every option at every note, remember the best way
    to get there. At the end, follow the best path backwards.
    """
    distances = np.array(distances)
    likes = np.log(np.maximum(chord, 0.001)) + PART_WEIGHT * np.log(np.maximum(part, 0.001))

    score, came_from, previous = None, [], None
    for i, note in enumerate(melody):
        options = note + distances
        fit = likes[i][options % 12]
        if avoid is not None:
            fit = fit - SAME_NOTE_COST * ((options - avoid[i]) % 12 == 0)

        if score is None:
            score = fit
        else:
            jump = np.abs(options[None, :] - previous[:, None])
            total = score[:, None] - MOVE_COST * jump
            came_from.append(total.argmax(axis=0))
            score = total.max(axis=0) + fit
        previous = options

    choice = int(score.argmax())
    path = [choice]
    for step in reversed(came_from):
        choice = int(step[choice])
        path.append(choice)
    return [int(note + distances[choice]) for note, choice in zip(melody, reversed(path))]


def harmonize(model, melody, key=None):
    """Return (notes above, notes below, key chances). Set key to e.g. "G major" to force it."""
    if key:
        home_name, mode = key.split()
        keys = {(librosa.note_to_midi(home_name) % 12, mode): 1.0}
    else:
        keys = key_chances(model, melody)
    chances = note_chances(model, melody, keys)

    below = choose_line(melody, chances["chord"], chances["alto"], BELOW)
    above = choose_line(melody, chances["chord"], chances["tenor"], ABOVE, avoid=below)
    return above, below, keys


def load_model():
    if not MODEL_FILE.exists():
        raise SystemExit("The model is not trained yet. Run this once: python train_harmony.py")
    return joblib.load(MODEL_FILE)
