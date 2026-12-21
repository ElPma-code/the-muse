"""The side model: should the second singer be above or below you?

The harmony model writes a part for each singer, but it cannot tell which one suits your
song: in the songs it learned from, both are always singing. So this model learns from the
only examples that count: the versions you picked yourself.

It looks at two clues:
  height       how high you sang. A low melody leaves little room for a voice below it.
  note_length  how long your notes are. Slow songs often suit a high harmony.
"""

import csv
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

CHOICES_FILE = Path("side_choices.csv")

# What each answer teaches the model. If you liked both, each side gets half a vote, so the
# model learns that this kind of song works either way. If you liked neither, the notes were
# the problem, not the side, so it is saved but teaches nothing about above or below.
VOTES = {"above": ["above"], "below": ["below"], "both": ["above", "below"], "neither": []}

# A model needs examples before it can predict anything, so it starts with these common-sense
# ones: (height, note_length in seconds, choice). Your own choices soon outnumber them.
STARTING_EXAMPLES = [
    (58, 0.35, "above"),  # you sang low
    (66, 0.35, "below"),  # you sang high
    (62, 0.70, "above"),  # a slow song
    (62, 0.175, "below"),  # a fast song
]


def measure(notes):
    """Return the two clues for a song: (height, note_length)."""
    seconds = [note["end"] - note["start"] for note in notes]
    height = np.average([note["midi"] for note in notes], weights=seconds)  # long notes count more
    return float(height), float(np.mean(seconds))


def load_choices():
    if not CHOICES_FILE.exists():
        return []
    with open(CHOICES_FILE, newline="") as file:
        return [(float(row["height"]), float(row["note_length"]), row["choice"]) for row in csv.DictReader(file)]


def save_choice(height, note_length, choice, notes):
    """Add one example. The melody is saved too, so you can try new clues on it later."""
    is_new = not CHOICES_FILE.exists()
    with open(CHOICES_FILE, "a", newline="") as file:
        writer = csv.writer(file)
        if is_new:
            writer.writerow(["height", "note_length", "choice", "melody", "seconds"])
        melody = " ".join(str(note["midi"]) for note in notes)
        seconds = " ".join(f"{note['end'] - note['start']:.2f}" for note in notes)
        writer.writerow([f"{height:.1f}", f"{note_length:.2f}", choice, melody, seconds])


def to_clues(height, note_length):
    """Bring both clues to a similar size, around 0, so that neither drowns out the other."""
    return [(height - 62) / 4, np.log2(note_length / 0.35)]  # log2: twice as slow = 1 more


def chance_of_above(height, note_length, choices):
    """Learn from the examples, then return how likely it is that you prefer "above"."""
    clues, answers, weights = [], [], []
    for h, length, choice in STARTING_EXAMPLES + choices:
        for side in VOTES[choice]:
            clues.append(to_clues(h, length))
            answers.append(side == "above")
            weights.append(1 / len(VOTES[choice]))
    model = LogisticRegression().fit(clues, answers, sample_weight=weights)
    return float(model.predict_proba([to_clues(height, note_length)])[0, 1])
