
import hashlib
import json
import logging
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

H5_PATH = Path("data/raw/KOAK-App/shard_0000.h5")
OUTPUT_PATH = Path(
    "data/processed/transcript_conflicts.json"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)


def analyze_transcript_conflicts() -> None:
    audio_groups = defaultdict(list)
    empty_count = 0

    with h5py.File(H5_PATH, "r") as h5_file:
        total_records = len(h5_file["waveforms"])

        for position in range(total_records):
            audio = np.asarray(
                h5_file["waveforms"][position]
            )

            if audio.size == 0:
                empty_count += 1
                continue

            raw = h5_file["metadata_json"][position]

            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")

            metadata = json.loads(raw)

            audio_hash = hashlib.sha256(
                audio.tobytes()
            ).hexdigest()

            transcript = (
                metadata.get("transcription_text") or ""
            ).strip()

            audio_groups[audio_hash].append({
                "position": position,
                "sample_index": int(
                    h5_file["sample_indices"][position]
                ),
                "callsign": metadata.get("callsign"),
                "icao24": metadata.get("icao24"),
                "transcript": transcript,
            })

    duplicate_groups = [
        records
        for records in audio_groups.values()
        if len(records) > 1
    ]

    conflict_groups = []

    for records in duplicate_groups:
        transcripts = {
            record["transcript"]
            for record in records
        }

        if len(transcripts) > 1:
            conflict_groups.append(records)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            conflict_groups,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n--- Transcript Conflict Analysis ---")
    print("Total records:", total_records)
    print("Empty audio records:", empty_count)
    print("Non-empty records:", total_records - empty_count)
    print("Duplicate audio groups:", len(duplicate_groups))
    print("Groups with transcript conflicts:", len(conflict_groups))
    print("Saved report:", OUTPUT_PATH)

    for group_number, records in enumerate(
        conflict_groups, start=1
    ):
        print(f"\n--- Conflict Group {group_number} ---")

        for record in records:
            print("Position:", record["position"])
            print("Sample index:", record["sample_index"])
            print("Callsign:", record["callsign"])
            print("Transcript:", record["transcript"])
            print()


if __name__ == "__main__":
    analyze_transcript_conflicts()
