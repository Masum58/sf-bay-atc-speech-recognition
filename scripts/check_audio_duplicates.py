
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


def check_audio_duplicates() -> None:
    if not H5_PATH.exists():
        raise FileNotFoundError(f"File not found: {H5_PATH}")

    audio_hashes = defaultdict(list)
    phrase_groups = defaultdict(list)

    with h5py.File(H5_PATH, "r") as h5_file:
        for i in range(len(h5_file["sample_indices"])):
            if int(h5_file["sample_indices"][i]) == -1:
                continue

            raw = h5_file["metadata_json"][i]

            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")

            metadata = json.loads(raw)

            audio = np.asarray(h5_file["waveforms"][i])

            # Identify identical audio waveforms.
            audio_hash = hashlib.sha256(
                audio.tobytes()
            ).hexdigest()

            audio_hashes[audio_hash].append({
                "index": i,
                "callsign": metadata.get("callsign"),
                "icao24": metadata.get("icao24"),
            })

            # Group samples sharing the same phrase information.
            phrase_key = (
                metadata.get("source_frequency"),
                metadata.get("phrase_start"),
                metadata.get("phrase_end"),
                metadata.get("transcription_text"),
            )

            phrase_groups[phrase_key].append({
                "index": i,
                "callsign": metadata.get("callsign"),
                "icao24": metadata.get("icao24"),
            })

    duplicate_audio = {
        key: value
        for key, value in audio_hashes.items()
        if len(value) > 1
    }

    repeated_phrases = {
        key: value
        for key, value in phrase_groups.items()
        if len(value) > 1
    }

    logging.info("Total unique audio hashes: %d", len(audio_hashes))
    logging.info("Identical audio groups: %d", len(duplicate_audio))
    logging.info("Repeated phrase groups: %d", len(repeated_phrases))

    logging.info("Examples of identical audio:")

    for group in list(duplicate_audio.values())[:5]:
        logging.info("%s", group)

    logging.info("Examples of repeated phrases:")

    for key, group in list(repeated_phrases.items())[:5]:
        logging.info("Phrase: %s", key)
        logging.info("Samples: %s", group)


if __name__ == "__main__":
    check_audio_duplicates()
