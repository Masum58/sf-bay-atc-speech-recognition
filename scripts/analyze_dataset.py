
import csv
import logging
from collections import Counter
from pathlib import Path

import numpy as np

DATA_DIR = Path("data/processed")
CSV_PATH = DATA_DIR / "transcripts.csv"

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def analyze_dataset() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    durations = []
    transcript_lengths = []
    callsigns = []
    audio_files = []

    with CSV_PATH.open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            duration = float(row["duration_seconds"])
            transcript = row["transcript"].strip()
            callsign = row["callsign"].strip()
            audio_file = row["audio_file"]

            durations.append(duration)
            transcript_lengths.append(len(transcript.split()))
            callsigns.append(callsign)
            audio_files.append(audio_file)

    if not durations:
        logging.warning("No samples found.")
        return

    duration_array = np.array(durations)

    logging.info("Total samples: %d", len(durations))
    logging.info("Average duration: %.2f seconds", np.mean(duration_array))
    logging.info("Minimum duration: %.2f seconds", np.min(duration_array))
    logging.info("Maximum duration: %.2f seconds", np.max(duration_array))
    logging.info("Total audio duration: %.2f minutes", np.sum(duration_array) / 60)

    logging.info("Average transcript words: %.2f", np.mean(transcript_lengths))
    logging.info("Empty transcripts: %d", sum(length == 0 for length in transcript_lengths))

    unique_callsigns = Counter(c for c in callsigns if c)

    logging.info("Unique callsigns: %d", len(unique_callsigns))
    logging.info("Most common callsigns:")

    for callsign, count in unique_callsigns.most_common(10):
        logging.info("  %s: %d", callsign, count)

    duplicate_files = len(audio_files) - len(set(audio_files))
    logging.info("Duplicate audio filenames: %d", duplicate_files)


if __name__ == "__main__":
    analyze_dataset()
