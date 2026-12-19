"""The harmony model: given a melody, which harmony notes would fit?

train_harmony.py teaches the model. phase2_harmony.py uses it on your singing.

Notes are MIDI numbers (60 = middle C). To the model, a note is its distance from the
home note of the song, from 0 to 11. That way it learns "a note 2 above home" once,
instead of learning it separately for all 12 keys.
"""

from pathlib import Path

import joblib
import librosa
import numpy as np

MODEL_FILE = Path("models/harmony_model.joblib")

MODES = ["major", "minor"]

NOTES_AROUND = 4  # how many notes before and after the model looks at: this is the context
NOTHING = 12  # stands for "no note here", before the song starts or after it ends

CLOSEST, FARTHEST = 3, 9  # the harmony stays 3 to 9 semitones away from the melody
MOVE_COST = 0.05  # higher = a calmer harmony line that jumps around less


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
    """For each melody note, return the chance that C, C#, D, ... would fit under it.

    If the key is unclear, every likely key gets a vote. Notes that work in all of them
    win, so a wrong guess about the key does not turn into a wrong note.
    """
    chances = np.zeros((len(melody), 12))
    for (home, mode), key_chance in keys.items():
        if key_chance > 0.01:
            fits = model["network"].predict_proba(describe(melody, home, mode))
            chances += key_chance * np.roll(fits, home, axis=1)  # from steps back to notes
    return chances


def choose_line(melody, chances, side):
    """Pick the harmony line that fits best as a whole, not one note at a time.

    This is the Viterbi algorithm: for every option at every note, remember the best way
    to get there. At the end, follow the best path backwards.
    """
    distances = np.arange(CLOSEST, FARTHEST + 1)
    if side == "below":
        distances = -distances

    score, came_from, previous = None, [], None
    for note, chance in zip(melody, chances):
        options = note + distances
        fit = np.log(np.maximum(chance[options % 12], 0.001))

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


def harmonize(model, melody, side="below", key=None):
    """Return (harmony notes, key chances) for a melody. Set key to e.g. "G major" to force it."""
    if key:
        home_name, mode = key.split()
        keys = {(librosa.note_to_midi(home_name) % 12, mode): 1.0}
    else:
        keys = key_chances(model, melody)
    return choose_line(melody, note_chances(model, melody, keys), side), keys


def load_model():
    if not MODEL_FILE.exists():
        raise SystemExit("The model is not trained yet. Run this once: python train_harmony.py")
    return joblib.load(MODEL_FILE)
