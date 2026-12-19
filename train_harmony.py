"""Teach the harmony model, using about 300 songs harmonized by J. S. Bach.

Run once:  python train_harmony.py

Each song has a melody and three voices written to go with it. For every melody note, the
model sees the notes around it and learns which of the 12 notes were in the chord below.
That is supervised learning: examples with the right answer attached.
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
    """Return one song as a melody, the chord under each note, and its key."""
    score = corpus.parse(path)
    if len(score.parts) != 4:
        return None

    key = score.analyze("key")
    home = key.tonic.pitchClass
    voices = [list(part.flatten().notes) for part in score.parts]
    if voices[3][-1].pitches[0].pitchClass != home:
        return None  # these songs end on the home note, so here the key is in doubt

    melody, chords = [], []
    for note in score.parts[0].stripTies().flatten().notes:
        # Look just after the note starts, to see what all four voices are singing.
        moment = note.offset + min(note.quarterLength, 1) / 4
        chord = {
            pitch.pitchClass
            for voice in voices
            for other in voice
            if other.offset <= moment < other.offset + other.quarterLength
            for pitch in other.pitches
        }
        melody.append(note.pitches[-1].midi)
        chords.append(chord)
    return {"melody": melody, "chords": chords, "home": home, "mode": key.mode}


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
    # Answer: twelve yes/no values, one for each note that could be in the chord.
    questions = np.concatenate([describe(s["melody"], s["home"], s["mode"]) for s in songs])
    answers = np.array(
        [[(s["home"] + step) % 12 in chord for step in range(12)] for s in songs for chord in s["chords"]],
        dtype=int,
    )
    # We stop after 15 rounds on purpose. With more, it starts memorizing the songs.
    network = MLPClassifier(hidden_layer_sizes=(64,), alpha=1.0, max_iter=15, learning_rate_init=0.002, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        network.fit(questions, answers)

    return {"melody_notes": melody_notes, "melody_moves": melody_moves, "network": network}


def third_above(note, home, mode):
    """The old rule, to compare with: two steps up the scale."""
    scale = [n for n in range(128) if (n - home) % 12 in SCALES[mode]]
    return [n for n in scale if n >= note][2 if note in scale else 1]


def test(model, songs):
    """On songs the model has not seen: how many harmony notes are in the real chord?"""
    total = rule_fits = model_fits = 0
    for song in songs:
        rule = [third_above(note, song["home"], song["mode"]) for note in song["melody"]]
        line, _ = harmonize(model, song["melody"])  # it has to work out the key by itself
        for chord, rule_note, model_note in zip(song["chords"], rule, line):
            total += 1
            rule_fits += rule_note % 12 in chord
            model_fits += model_note % 12 in chord
    return rule_fits / total, model_fits / total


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
    rule_score, model_score = test(train(practice), exam)
    print("Harmony notes that fit the real chord:")
    print(f"  always a third above:  {rule_score:.0%}  (and this rule is told the key)")
    print(f"  trained model:         {model_score:.0%}  (finds the key by itself)\n")

    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(train(songs), MODEL_FILE)  # the test is done, so now learn from every song
    print(f"Saved the model to {MODEL_FILE}. Now run: python phase2_harmony.py")


if __name__ == "__main__":
    main()
