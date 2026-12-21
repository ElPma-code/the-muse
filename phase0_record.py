"""Phase 0: record your voice, save it, play it back.

Run:  python phase0_record.py
"""

from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 44100  # how many numbers describe one second of sound
SECONDS = 35
OUTPUT_FILE = Path("recordings/my_voice.wav")


def record(seconds, sample_rate):
    """Record from the default mic and return a 1-D array of samples."""
    number_of_samples = int(seconds * sample_rate)
    audio = sd.rec(number_of_samples, samplerate=sample_rate, channels=1, dtype="float32")
    sd.wait()  # sd.rec returns immediately, so wait until the recording is full
    return audio[:, 0]  # shape (samples, 1 channel) -> (samples,)


def main():
    input(f"Press Enter, then sing for {SECONDS} seconds... ")
    print("Recording...")
    audio = record(SECONDS, SAMPLE_RATE)
    print("Done.\n")

    # Audio is just a list of numbers between -1 and 1.
    loudest = np.abs(audio).max()
    print(f"Number of samples: {len(audio)}  ({SECONDS} s x {SAMPLE_RATE} per second)")
    print(f"Ten samples from the middle: {audio[len(audio) // 2:][:10].round(3)}")
    print(f"Loudest sample: {loudest:.3f}")

    if loudest < 0.01:
        print(
            "\nThat is almost silent. On a Mac, check System Settings > Privacy & Security >"
            "\nMicrophone, and allow the app you run this from. Then restart that app."
        )
    elif loudest < 0.1:
        print("\nA bit quiet. Move closer to the mic or sing louder, so you stand out from room noise.")
    elif loudest > 0.99:
        print("\nToo loud: the sound is being cut off (clipping). Move back from the mic.")

    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    sf.write(OUTPUT_FILE, audio, SAMPLE_RATE)
    print(f"\nSaved to {OUTPUT_FILE}. Playing it back...")

    sd.play(audio, SAMPLE_RATE)
    sd.wait()


if __name__ == "__main__":
    main()
