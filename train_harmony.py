"""Teach the harmony model, using about 300 songs harmonized by J. S. Bach.

Run once:  python train_harmony.py

Each song has a melody and three voices written to go with it: alto, tenor and bass. For
every melody note, the model sees the notes around it and learns three things: which notes
were in the chord, what the alto sang, and what the tenor sang. That is supervised
learning: examples with the right answer attached.
"""

import warnings

import joblib
import numpy as np
from music21 import corpus
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

from harmony_model import MODEL_FILE, MODES, describe, harmonize

SCALES = {"major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10]}


def read_song(path):
    """Return one song: its key, its melody, and what the other voices sang under each note."""
    score = corpus.parse(path)
    if len(score.parts) != 4:
        return None

    key = score.analyze("key")
    home = key.tonic.pitchClass
    voices = [list(part.flatten().notes) for part in score.parts]
    if voices[3][-1].pitches[0].pitchClass != home:
        return None  # these songs end on the home note, so here the key is in doubt

    melody, others = [], []
    for note in score.parts[0].stripTies().flatten().notes:
        # Look just after the note starts, to see what all four voices are singing.
        moment = note.offset + min(note.quarterLength, 1) / 4
        now = [
            [n.pitches[-1].midi for n in voice if n.offset <= moment < n.offset + n.quarterLength]
            for voice in voices
        ]
        if all(now):  # skip the moments where a voice is resting
            melody.append(note.pitches[-1].midi)
            others.append([voice[0] for voice in now[1:]])  # alto, tenor, bass
    return {"melody": melody, "others": others, "home": home, "mode": key.mode}


def right_answers(song):
    """Return 36 yes/no values per melody note: 12 for the chord, 12 for alto, 12 for tenor."""
    rows = []
    for note, (alto, tenor, bass) in zip(song["melody"], song["others"]):
        steps = lambda *notes: [int(step in {(n - song["home"]) % 12 for n in notes}) for step in range(12)]
        rows.append(steps(note, alto, tenor, bass) + steps(alto) + steps(tenor))
    return np.array(rows)


def train(songs):
    """Learn from the songs and return the model."""
    # Part 1: count how often each melody note is followed by each other one. The counts
    # start at 0.5 so that a move we never saw is unlikely, but not impossible.
    melody_notes = {mode: np.full(12, 0.5) for mode in MODES}
    melody_moves = {mode: np.full((12, 12), 0.5) for mode in MODES}
    for song in songs:
        steps = [(note - song["home"]) % 12 for note in song["melody"]]
        np.add.at(melody_notes[song["mode"]], steps, 1)
        np.add.at(melody_moves[song["mode"]], (steps[:-1], steps[1:]), 1)
    for mode in MODES:
        melody_notes[mode] /= melody_notes[mode].sum()
        melody_moves[mode] /= melody_moves[mode].sum(axis=1, keepdims=True)

    # Part 2: a small neural network. Question: a melody note and its neighbours.
    # Answer: what the other voices sang there.
    questions, answers = [], []
    for song in songs:
        # Bach liked to end sad songs on a happy chord. That sounds odd in most other music,
        # so the model does not get to see the last note of songs in a minor key.
        end = -1 if song["mode"] == "minor" else None
        questions.append(describe(song["melody"], song["home"], song["mode"])[:end])
        answers.append(right_answers(song)[:end])
    # We stop after 15 rounds on purpose. With more, it starts memorizing the songs.
    network = MLPClassifier(hidden_layer_sizes=(64,), alpha=1.0, max_iter=15, learning_rate_init=0.002, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        network.fit(np.concatenate(questions), np.concatenate(answers))

    return {"melody_notes": melody_notes, "melody_moves": melody_moves, "network": network}


def third_above(note, home, mode):
    """The old rule, to compare with: two steps up the scale."""
    scale = [n for n in range(128) if (n - home) % 12 in SCALES[mode]]
    return [n for n in scale if n >= note][2 if note in scale else 1]


def test(model, songs):
    """On songs the model has not seen, return the share of notes where ..."""
    counts = {"rule fits": 0, "above fits": 0, "below fits": 0, "same note": 0}
    total = 0
    for song in songs:
        melody = song["melody"]
        above, below, _ = harmonize(model, melody)  # it has to work out the key by itself
        for note, others, high, low in zip(melody, song["others"], above, below):
            chord = {n % 12 for n in [note, *others]}
            total += 1
            counts["rule fits"] += third_above(note, song["home"], song["mode"]) % 12 in chord
            counts["above fits"] += high % 12 in chord
            counts["below fits"] += low % 12 in chord
            counts["same note"] += high % 12 == low % 12
    return {name: count / total for name, count in counts.items()}


def main():
    print("Reading the songs...")
    paths = [path for path in corpus.getComposer("bach") if "bwv" in str(path).lower()]
    songs = [song for song in map(read_song, paths) if song]
    print(f"{len(songs)} songs, {sum(len(song['melody']) for song in songs)} melody notes\n")

    # Keep some songs hidden, to test on. Bach often reused a tune, so versions of the same
    # tune must stay together. Otherwise the test would contain tunes it already knows.
    tunes = [tuple(np.diff(song["melody"][:7])) for song in songs]
    names = sorted(set(tunes))
    np.random.default_rng(0).shuffle(names)
    hidden = set(map(tuple, names[: len(names) // 5]))
    practice = [song for song, tune in zip(songs, tunes) if tune not in hidden]
    exam = [song for song, tune in zip(songs, tunes) if tune in hidden]

    print(f"Training on {len(practice)} songs, testing on {len(exam)} others...")
    score = test(train(practice), exam)
    print("Harmony notes that fit the real chord:")
    print(f"  always a third above:     {score['rule fits']:.0%}  (and this rule is told the key)")
    print(f"  trained singer above:     {score['above fits']:.0%}  (finds the key by itself)")
    print(f"  trained singer below:     {score['below fits']:.0%}")
    print(f"Both singers on the same note: {score['same note']:.0%} of the time\n")

    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(train(songs), MODEL_FILE)  # the test is done, so now learn from every song
    print(f"Saved the model to {MODEL_FILE}. Now run: python phase2_harmony.py")


if __name__ == "__main__":
    main()
