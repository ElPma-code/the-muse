"""Phase 1: turn a recording into a list of the notes you sang.

Run:  python phase1_notes.py                    (uses the phase 0 recording)
      python phase1_notes.py path/to/other.wav
"""

import sys
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_FILE = Path("recordings/my_voice.wav")
PLOT_FILE = Path("recordings/pitch_plot.png")

# Only look for pitches a singer can reach. A narrower range means fewer octave mistakes.
LOWEST_NOTE = "C2"
HIGHEST_NOTE = "C6"

MAX_DRIFT = 0.7  # semitones a voice may wobble and still count as the same note
MIN_NOTE_SECONDS = 0.1  # anything shorter is a slide or a glitch, not a note
QUIET = 0.1  # ignore moments below 10% of your loudest singing (room noise, breaths)

# A very short note, very far from the notes around it, is a mistake by the pitch tracker.
MISTAKE_SECONDS = 0.3
MISTAKE_JUMP = 8  # semitones


def detect_pitch(audio, sample_rate):
    """Return (times, midi): the pitch at each moment, with NaN where nobody is singing."""
    hz, _, _ = librosa.pyin(
        audio,
        fmin=librosa.note_to_hz(LOWEST_NOTE),
        fmax=librosa.note_to_hz(HIGHEST_NOTE),
        sr=sample_rate,
    )
    times = librosa.times_like(hz, sr=sample_rate)

    loudness = librosa.feature.rms(y=audio)[0]
    hz[loudness < QUIET * loudness.max()] = np.nan

    # Hz doubles every octave, which is awkward to compare. MIDI numbers go up by
    # exactly 1 per semitone (60 = middle C), so "how far apart" is a subtraction.
    midi = librosa.hz_to_midi(hz)
    return times, midi


def group_into_notes(times, midi):
    """Join neighbouring moments of similar pitch into notes."""
    notes = []
    current = []  # the pitches that belong to the note we are building
    start = 0.0

    def finish_note(end):
        if current and end - start >= MIN_NOTE_SECONDS:
            # The median ignores the slide into a note better than the mean does.
            notes.append({"start": start, "end": end, "pitch": float(np.median(current))})

    for time, pitch in zip(times, midi):
        silent = np.isnan(pitch)
        moved_away = bool(current) and abs(pitch - np.median(current)) > MAX_DRIFT

        if silent or moved_away:
            finish_note(time)
            current = []
        if not silent:
            if not current:
                start = time
            current.append(pitch)

    finish_note(times[-1])
    return drop_mistakes(notes)


def drop_mistakes(notes):
    """Remove short notes that jump far away from both neighbours, e.g. F4, A5, D4."""
    kept = []
    for i, note in enumerate(notes):
        neighbours = notes[max(i - 1, 0) : i] + notes[i + 1 : i + 2]
        short = note["end"] - note["start"] < MISTAKE_SECONDS
        far = all(abs(note["pitch"] - other["pitch"]) >= MISTAKE_JUMP for other in neighbours)
        if not (neighbours and short and far):
            kept.append(note)
    return kept


def name_notes(notes):
    """Snap each note to the nearest piano key, and return how far off the piano you sang.

    Without a backing track, most people sing a little above or below the piano's
    tuning. We measure that shared offset and remove it before rounding. Otherwise a
    note halfway between two keys could round either way.
    """
    # How far each note is past a whole number, as an angle on a circle, because
    # 0.99 and 0.01 are neighbours: both are almost exactly on a piano key.
    angles = np.array([note["pitch"] for note in notes]) * 2 * np.pi
    offset = float(np.angle(np.mean(np.exp(1j * angles))) / (2 * np.pi))

    for note in notes:
        note["midi"] = round(note["pitch"] - offset)
    return offset


def print_notes(notes):
    print(" start    end   note   MIDI   step from previous note")
    previous = None
    for note in notes:
        step = "" if previous is None else f"{note['midi'] - previous:+d}"
        name = librosa.midi_to_note(note["midi"])
        print(f"{note['start']:5.2f}s {note['end']:5.2f}s   {name:<5}  {note['midi']:>3}   {step:>4}")
        previous = note["midi"]


def plot_notes(times, midi, notes):
    """Draw the pitch as a line, with the detected notes as bars behind it."""
    ink, grid, blue = "#666666", "#e8e8e8", "#257de0"
    fig, ax = plt.subplots(figsize=(11, 5))

    for note in notes:
        ax.plot([note["start"], note["end"]], [note["midi"]] * 2,
                color=blue, alpha=0.22, linewidth=13, solid_capstyle="butt")
        ax.annotate(librosa.midi_to_note(note["midi"]),
                    ((note["start"] + note["end"]) / 2, note["midi"]),
                    xytext=(0, -20), textcoords="offset points", ha="center", va="center",
                    color="#191919")
    ax.plot(times, midi, color=blue, linewidth=2)

    sung = [note["midi"] for note in notes]
    ticks = range(min(sung) - 2, max(sung) + 3)
    ax.set_ylim(ticks[0], ticks[-1])
    ax.set_yticks(ticks, [librosa.midi_to_note(tick) for tick in ticks])
    ax.set_xlim(0, times[-1])
    ax.set_xlabel("Time (seconds)", color=ink)
    ax.set_title("What you sang (line) and the notes detected (bars)", loc="left")
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=ink, length=0, pad=8)
    ax.spines[:].set_visible(False)

    fig.tight_layout()
    PLOT_FILE.parent.mkdir(exist_ok=True)
    fig.savefig(PLOT_FILE, dpi=150)
    print(f"\nPlot saved to {PLOT_FILE}. Close the plot window to finish.")
    plt.show()


def main():
    audio_file = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_FILE
    if not audio_file.exists():
        sys.exit(f"Cannot find {audio_file}. Record something first: python phase0_record.py")

    audio, sample_rate = librosa.load(audio_file)
    print(f"Listening to {audio_file}...\n")

    times, midi = detect_pitch(audio, sample_rate)
    notes = group_into_notes(times, midi)
    if not notes:
        sys.exit("No notes found. Try singing louder, closer to the mic, on a steady 'la'.")

    offset = name_notes(notes)
    print_notes(notes)
    print(f"\nYour tuning compared to a piano: {offset * 100:+.0f} cents (100 cents = 1 semitone)")
    plot_notes(times, midi - offset, notes)  # minus offset, so the line lands on the bars


if __name__ == "__main__":
    main()
