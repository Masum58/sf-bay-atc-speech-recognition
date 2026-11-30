
import csv
import json
import logging
from pathlib import Path

import h5py
import numpy as np
from scipy.io import wavfile
from tqdm import tqdm


H5_PATH = Path("data/raw/KOAK-App/shard_0000.h5")
OUTPUT_DIR = Path("data/processed")
AUDIO_DIR = OUTPUT_DIR / "audio"
CSV_PATH = OUTPUT_DIR / "transcripts.csv"

MAX_SAMPLES = 100

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)

AUDIO_DIR.mkdir(parents=True, exist_ok=True)


def decode_metadata(raw_metadata) -> dict:
    """Decode metadata JSON stored inside HDF5."""

    if isinstance(raw_metadata, bytes):
        raw_metadata = raw_metadata.decode("utf-8")

    return json.loads(raw_metadata)


def extract_samples() -> None:
    if not H5_PATH.exists():
        raise FileNotFoundError(
            f"HDF5 file not found: {H5_PATH}"
        )

    records = []

    with h5py.File(H5_PATH, "r") as h5_file:

        total_rows = len(h5_file["sample_indices"])

        for i in tqdm(range(total_rows), desc="Extracting"):

            sample_index = int(h5_file["sample_indices"][i])

            if sample_index == -1:
                continue

            metadata = decode_metadata(
                h5_file["metadata_json"][i]
            )

            transcript = metadata.get("transcription_text")

            if not isinstance(transcript, str) or not transcript.strip():
                continue

            audio = np.asarray(
                h5_file["waveforms"][i],
                dtype=np.int16,
            )

            if audio.size == 0:
                continue

            sample_rate = int(
                metadata.get("audio_sample_rate", 16000)
            )

            if sample_rate != 16000:
                logging.warning(
                    "Unexpected sample rate: %s",
                    sample_rate,
                )

            filename = f"sample_{sample_index:06d}.wav"
            audio_path = AUDIO_DIR / filename

            wavfile.write(
                str(audio_path),
                sample_rate,
                audio,
            )

            records.append({
                "sample_index": sample_index,
                "audio_file": filename,
                "transcript": transcript.strip(),
                "callsign": metadata.get("callsign", ""),
                "source_frequency": metadata.get(
                    "source_frequency", ""
                ),
                "duration_seconds": round(
                    len(audio) / sample_rate, 3
                ),
            })

            if len(records) >= MAX_SAMPLES:
                break

    fieldnames = [
        "sample_index",
        "audio_file",
        "transcript",
        "callsign",
        "source_frequency",
        "duration_seconds",
    ]

    with CSV_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(records)

    logging.info("Extraction completed.")
    logging.info("Extracted samples: %d", len(records))
    logging.info("Audio directory: %s", AUDIO_DIR)
    logging.info("Transcript CSV: %s", CSV_PATH)


if __name__ == "__main__":
    extract_samples()
