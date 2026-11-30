import csv
import hashlib
import json
import logging
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import soundfile as sf


H5_PATH = Path("data/raw/KOAK-App/shard_0000.h5")
OUTPUT_DIR = Path("data/processed/cleaned")
AUDIO_DIR = OUTPUT_DIR / "audio"

SPLIT_RATIOS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}

SEED = 42

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


class UnionFind:
    def __init__(self):
        self.parent = {}

    def add(self, item):
        self.parent.setdefault(item, item)

    def find(self, item):
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, a, b):
        root_a = self.find(a)
        root_b = self.find(b)

        if root_a != root_b:
            self.parent[root_b] = root_a


def get_audio_hash(audio: np.ndarray, sample_rate: int) -> str:
    payload = (
        str(sample_rate).encode("utf-8")
        + np.asarray(audio, dtype=np.int16).tobytes()
    )
    return hashlib.sha256(payload).hexdigest()


def load_records():
    records = []
    audio_to_flight = {}
    transcripts_by_hash = defaultdict(set)
    uf = UnionFind()

    stats = {
        "total_rows": 0,
        "empty_audio": 0,
        "empty_transcript": 0,
        "invalid_index": 0,
        "invalid_sample_rate": 0,
    }

    with h5py.File(H5_PATH, "r") as h5_file:
        total_rows = len(h5_file["waveforms"])

        for position in range(total_rows):
            stats["total_rows"] += 1

            sample_index = int(h5_file["sample_indices"][position])

            if sample_index == -1:
                stats["invalid_index"] += 1
                continue

            metadata = json.loads(
                h5_file["metadata_json"][position].decode("utf-8")
            )

            audio = np.asarray(
                h5_file["waveforms"][position],
                dtype=np.int16,
            )

            if audio.size == 0:
                stats["empty_audio"] += 1
                continue

            transcript = str(
                metadata.get("transcription_text", "")
            ).strip()

            if not transcript:
                stats["empty_transcript"] += 1
                continue

            sample_rate = int(
                metadata.get("audio_sample_rate", 0)
            )

            if sample_rate != 16000:
                stats["invalid_sample_rate"] += 1
                continue

            flight_key = (
                str(metadata["icao24"]),
                str(metadata["flight_start"]),
            )

            audio_hash = get_audio_hash(audio, sample_rate)

            uf.add(flight_key)

            if audio_hash in audio_to_flight:
                uf.union(
                    flight_key,
                    audio_to_flight[audio_hash],
                )
            else:
                audio_to_flight[audio_hash] = flight_key

            transcripts_by_hash[audio_hash].add(transcript)

            records.append({
                "position": position,
                "sample_index": sample_index,
                "audio": audio,
                "audio_hash": audio_hash,
                "sample_rate": sample_rate,
                "transcript": transcript,
                "flight_key": flight_key,
                "source_frequency": metadata.get(
                    "source_frequency", ""
                ),
                "callsign": metadata.get("callsign", ""),
            })

    return records, uf, transcripts_by_hash, stats


def build_components(records, uf):
    components = defaultdict(list)

    for record in records:
        root = uf.find(record["flight_key"])
        components[root].append(record)

    return list(components.values())


def assign_splits(components):
    unique_counts = [
        len({record["audio_hash"] for record in group})
        for group in components
    ]

    total_unique = sum(unique_counts)

    targets = {
        name: total_unique * ratio
        for name, ratio in SPLIT_RATIOS.items()
    }

    def score(counts):
        return sum(
            ((counts[name] - targets[name]) / total_unique) ** 2
            for name in SPLIT_RATIOS
        )

    import random

    rng = random.Random(SEED)
    best_assignment = None
    best_score = float("inf")

    for _ in range(500):
        order = sorted(
            range(len(components)),
            key=lambda i: -unique_counts[i],
        )

        rng.shuffle(order)

        # Restore descending order while randomizing equal-size groups.
        order.sort(key=lambda i: -unique_counts[i])

        assignment = {name: [] for name in SPLIT_RATIOS}
        counts = {name: 0 for name in SPLIT_RATIOS}

        for index in order:
            split = min(
                SPLIT_RATIOS,
                key=lambda name: score({
                    **counts,
                    name: counts[name] + unique_counts[index],
                }),
            )

            assignment[split].append(index)
            counts[split] += unique_counts[index]

        current_score = score(counts)

        if current_score < best_score:
            best_score = current_score
            best_assignment = assignment

    return best_assignment


def main():
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    records, uf, transcripts_by_hash, stats = load_records()

    conflicts = {
        audio_hash: transcripts
        for audio_hash, transcripts in transcripts_by_hash.items()
        if len(transcripts) > 1
    }

    logger.info("Dataset statistics: %s", stats)
    logger.info("Valid records: %d", len(records))
    logger.info("Unique audio: %d", len(transcripts_by_hash))
    logger.info("Flight groups: %d", len(uf.parent))
    logger.info("Transcript conflicts: %d", len(conflicts))

    if conflicts:
        report_path = OUTPUT_DIR / "transcript_conflicts.json"

        with report_path.open("w", encoding="utf-8") as file:
            json.dump(
                {
                    audio_hash: sorted(transcripts)
                    for audio_hash, transcripts in conflicts.items()
                },
                file,
                indent=2,
                ensure_ascii=False,
            )

        raise RuntimeError(
            f"Transcript conflicts found. See {report_path}"
        )

    components = build_components(records, uf)
    assignment = assign_splits(components)

    # Deduplicate only after component assignment.
    seen_hashes = set()
    manifest_rows = {
        name: [] for name in SPLIT_RATIOS
    }

    for split_name, group_indices in assignment.items():
        for group_index in group_indices:
            for record in components[group_index]:
                audio_hash = record["audio_hash"]

                if audio_hash in seen_hashes:
                    continue

                seen_hashes.add(audio_hash)

                filename = f"{audio_hash}.wav"
                audio_path = AUDIO_DIR / filename

                sf.write(
                    str(audio_path),
                    record["audio"],
                    record["sample_rate"],
                    subtype="PCM_16",
                )

                manifest_rows[split_name].append({
                    "sample_index": record["sample_index"],
                    "audio_file": str(audio_path),
                    "transcript": record["transcript"],
                    "callsign": record["callsign"],
                    "source_frequency": record["source_frequency"],
                    "sample_rate": record["sample_rate"],
                    "duration_seconds": (
                        len(record["audio"]) / record["sample_rate"]
                    ),
                    "audio_hash": audio_hash,
                })

    for split_name, rows in manifest_rows.items():
        manifest_path = OUTPUT_DIR / f"{split_name}.csv"

        with manifest_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            if rows:
                writer = csv.DictWriter(
                    file,
                    fieldnames=list(rows[0].keys()),
                )
                writer.writeheader()
                writer.writerows(rows)

        logger.info(
            "%s: %d unique audio samples",
            split_name,
            len(rows),
        )

    logger.info("Prepared dataset saved to %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()
