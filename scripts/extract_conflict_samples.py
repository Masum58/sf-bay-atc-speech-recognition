
import json
import logging
from pathlib import Path

import h5py
import numpy as np
from scipy.io import wavfile

H5_PATH = Path("data/raw/KOAK-App/shard_0000.h5")
OUTPUT_DIR = Path("data/processed/conflict_samples")

SAMPLE_INDICES = [3023, 3025, 3231]

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)


def extract_conflict_samples() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with h5py.File(H5_PATH, "r") as h5_file:
        for index in SAMPLE_INDICES:
            if int(h5_file["sample_indices"][index]) == -1:
                logging.warning("Invalid sample index: %d", index)
                continue

            raw = h5_file["metadata_json"][index]

            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")

            metadata = json.loads(raw)

            audio = np.asarray(
                h5_file["waveforms"][index]
            )

            sample_rate = int(
                metadata["audio_sample_rate"]
            )

            output_path = (
                OUTPUT_DIR / f"sample_{index}.wav"
            )

            wavfile.write(
                str(output_path),
                sample_rate,
                audio.astype(np.int16),
            )

            logging.info("Saved: %s", output_path)
            logging.info(
                "Transcript: %s",
                metadata.get("transcription_text"),
            )


if __name__ == "__main__":
    extract_conflict_samples()
