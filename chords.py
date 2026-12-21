"""Chord knowledge: which notes are in a chord, and which of them a second singer should sing.

There is no machine learning in choose_note: these are music rules, and you can change them.
"""

import librosa
import numpy as np

# A chord is a root note with others stacked on top, counted in semitones from the root.
SHAPES = {
    "": [0, 4, 7],  # major: bright
    "m": [0, 3, 7],  # minor: darker. Only the middle note is different
    "dim": [0, 3, 6],  # diminished: tense
    "7": [0, 4, 7, 10],  # wants to move on to another chord
    "maj7": [0, 4, 7, 11],  # soft and jazzy
    "m7": [0, 3, 7, 10],  # mellow and jazzy
    "6": [0, 4, 7, 9],  # old-time jazz
}
ROOTS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

CLOSEST = 2  # semitones: a chord note only 1 away from you would rub against your note
HIGH_REACH = 6  # the high singer stays close: far above you, it starts to sound unnatural
LOW_REACH = 9  # the low singer has more room

CHANGE_COST = 4.5  # higher = guess fewer chord changes


def chord_notes(name):
    """Look up a chord, e.g. "Am" -> {9, 0, 4}, which are A, C and E (0 = C, 11 = B)."""
    root = name[:2] if name[1:2] in ("#", "b") else name[:1]
    shape = name[len(root) :]
    if root not in ROOTS + ["Db", "D#", "Gb", "G#", "A#"] or shape not in SHAPES:
        raise SystemExit(f'I do not know the chord "{name}". Try one like C, Am, F#m, Bb7 or Dmaj7.')
    return {(librosa.note_to_midi(root) + step) % 12 for step in SHAPES[shape]}


def choose_note(melody_note, chord, direction, previous, taken=None):
    """Choose one singer's next note. direction is 1 for above you, -1 for below you.

    previous is the note this singer is on now. taken is what the other singer sings.
    """
    # The chord's notes on this side of you, nearest first.
    gaps = [gap for gap in range(CLOSEST, 13) if (melody_note + direction * gap) % 12 in chord]
    reach = HIGH_REACH if direction == 1 else LOW_REACH
    near = [gap for gap in gaps if gap <= reach] or gaps[:1]
    options = [melody_note + direction * gap for gap in near]

    # Two singers on the same note (even an octave apart) sound like one, so avoid that.
    if taken is not None:
        options = [note for note in options if (note - taken) % 12 != 0] or options

    # Good singers are lazy: if the note they are on still fits, they stay there.
    if previous in options:
        return previous
    return options[0]  # otherwise, the chord note nearest to you


def chord_at(time, chords):
    """Return the name of the chord that is playing at this time."""
    started = [name for start, name in chords if start <= time]
    return started[-1] if started else chords[0][1]


def guess_chords(notes, chances):
    """Guess the chords for a melody, as a list like [(0.0, "C"), (2.5, "Am")].

    chances comes from the trained model: for each melody note, how likely each of the 12
    notes is to be in the chord. Here we find the real chords that match those best.
    """
    names = [root + shape for root in ROOTS for shape in ("", "m")]
    inside = np.array([[step in chord_notes(name) for step in range(12)] for name in names])

    # A chord matches if its notes are likely, and the other notes are not.
    likely = np.clip(chances, 0.01, 0.99)
    match = np.log(likely) @ inside.T + np.log(1 - likely) @ ~inside.T

    # The same idea as choose_line in harmony_model.py: the best path through all the
    # chords, where each change has a cost, so the chords do not change on every note.
    score, came_from = match[0], []
    for i in range(1, len(notes)):
        total = score[:, None] - CHANGE_COST * (1 - np.eye(len(names)))
        came_from.append(total.argmax(axis=0))
        score = total.max(axis=0) + match[i]

    path = [int(score.argmax())]
    for step in reversed(came_from):
        path.append(int(step[path[-1]]))
    path.reverse()

    chords = [(0.0, names[path[0]])]
    for note, before, now in zip(notes[1:], path, path[1:]):
        if now != before:
            chords.append((round(float(note["start"]), 2), names[now]))
    return chords
