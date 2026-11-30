
import hashlib
import json
import logging
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

H5_PATH = Path("data/raw/KOAK-App/shard_0000.h5")

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)


def check_label_conflicts() -> None:
    if not H5_PATH.exists():
        raise FileNotFoundError(f"File not found: {H5_PATH}")

    groups = defaultdict(list)

    with h5py.File(H5_PATH, "r") as h5_file:
        for i in range(len(h5_file["sample_indices"])):
            if int(h5_file["sample_indices"][i]) == -1:
                continue

            raw = h5_file["metadata_json"][i]

            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")

            metadata = json.loads(raw)

            audio = np.asarray(h5_file["waveforms"][i])

            audio_hash = hashlib.sha256(
                audio.tobytes()
            ).hexdigest()

            groups[audio_hash].append({
                "index": i,
                "callsign": metadata.get("callsign"),
                "icao24": metadata.get("icao24"),
                "transcript": metadata.get("transcription_text"),
            })

    duplicate_groups = [
        samples
        for samples in groups.values()
        if len(samples) > 1
    ]

    conflict_groups = []

    for samples in duplicate_groups:
        transcripts = {
            sample["transcript"]
            for sample in samples
        }

        if len(transcripts) > 1:
            conflict_groups.append(samples)

    logging.info("Duplicate audio groups: %d", len(duplicate_groups))
    logging.info("Groups with different transcripts: %d", len(conflict_groups))

    logging.info("Examples of transcript conflicts:")

    for samples in conflict_groups[:10]:
        logging.info("Audio group:")

        for sample in samples:
            logging.info(
                "Index: %s | Callsign: %s | ICAO24: %s | Transcript: %s",
                sample["index"],
                sample["callsign"],
                sample["icao24"],
                sample["transcript"],
            )


if __name__ == "__main__":
    check_label_conflicts()
