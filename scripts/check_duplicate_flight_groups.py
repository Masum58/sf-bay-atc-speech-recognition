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


def main() -> None:
    if not H5_PATH.exists():
        raise FileNotFoundError(f"File not found: {H5_PATH}")

    audio_groups = defaultdict(lambda: {
        "count": 0,
        "flights": set(),
    })

    valid_records = 0
    empty_audio = 0

    with h5py.File(H5_PATH, "r") as h5_file:
        for i in range(len(h5_file["sample_indices"])):
            sample_index = int(h5_file["sample_indices"][i])

            if sample_index == -1:
                continue

            raw_metadata = h5_file["metadata_json"][i]

            if isinstance(raw_metadata, bytes):
                raw_metadata = raw_metadata.decode("utf-8")

            metadata = json.loads(raw_metadata)

            audio = np.asarray(
                h5_file["waveforms"][i],
                dtype=np.int16,
            )

            if audio.size == 0:
                empty_audio += 1
                continue

            flight_key = (
                metadata["icao24"],
                metadata["flight_start"],
            )

            audio_hash = hashlib.sha256(
                audio.tobytes()
            ).hexdigest()

            audio_groups[audio_hash]["count"] += 1
            audio_groups[audio_hash]["flights"].add(flight_key)

            valid_records += 1

    duplicate_groups = [
        group
        for group in audio_groups.values()
        if group["count"] > 1
    ]

    cross_flight = [
        group
        for group in duplicate_groups
        if len(group["flights"]) > 1
    ]

    same_flight_only = [
        group
        for group in duplicate_groups
        if len(group["flights"]) == 1
    ]

    logging.info("Valid non-empty audio: %d", valid_records)
    logging.info("Empty audio: %d", empty_audio)
    logging.info("Unique audio hashes: %d", len(audio_groups))
    logging.info("Duplicate audio groups: %d", len(duplicate_groups))
    logging.info("Duplicates across multiple flights: %d", len(cross_flight))
    logging.info("Duplicates within same flight only: %d", len(same_flight_only))


if __name__ == "__main__":
    main()