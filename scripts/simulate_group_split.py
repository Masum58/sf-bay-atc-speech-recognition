import hashlib
import json
import random
from collections import defaultdict

import h5py
import numpy as np

H5_PATH = "data/raw/KOAK-App/shard_0000.h5"
SEED = 42
TRIALS = 500

TARGET_RATIOS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}


class UnionFind:
    def __init__(self):
        self.parent = {}

    def add(self, item):
        if item not in self.parent:
            self.parent[item] = item

    def find(self, item):
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, a, b):
        root_a = self.find(a)
        root_b = self.find(b)

        if root_a != root_b:
            self.parent[root_b] = root_a


def make_audio_hash(audio):
    audio_bytes = np.asarray(audio, dtype=np.int16).tobytes()
    return hashlib.sha256(audio_bytes).hexdigest()


def main():
    uf = UnionFind()

    audio_to_flight = {}
    audio_transcripts = defaultdict(set)
    flight_records = defaultdict(list)

    empty_audio = 0
    empty_transcript = 0
    sample_count = 0

    with h5py.File(H5_PATH, "r") as f:
        for position in range(len(f["waveforms"])):
            sample_index = int(f["sample_indices"][position])

            if sample_index == -1:
                continue

            metadata = json.loads(
                f["metadata_json"][position].decode("utf-8")
            )

            transcript = str(
                metadata.get("transcription_text", "")
            ).strip()

            audio = np.asarray(
                f["waveforms"][position],
                dtype=np.int16,
            )

            if audio.size == 0:
                empty_audio += 1
                continue

            if not transcript:
                empty_transcript += 1
                continue

            sample_rate = int(metadata.get("audio_sample_rate", 16000))
            audio_hash = (sample_rate, make_audio_hash(audio))

            flight_key = (
                str(metadata["icao24"]),
                str(metadata["flight_start"]),
            )

            uf.add(flight_key)

            audio_transcripts[audio_hash].add(transcript)
            flight_records[flight_key].append(audio_hash)

            if audio_hash in audio_to_flight:
                uf.union(flight_key, audio_to_flight[audio_hash])
            else:
                audio_to_flight[audio_hash] = flight_key

            sample_count += 1

    # Check whether identical audio has conflicting transcripts.
    conflicts = {
        audio_hash: transcripts
        for audio_hash, transcripts in audio_transcripts.items()
        if len(transcripts) > 1
    }

    print("\n--- Dataset Summary ---")
    print(f"Valid audio records: {sample_count}")
    print(f"Empty audio records: {empty_audio}")
    print(f"Empty transcript records: {empty_transcript}")
    print(f"Unique audio recordings: {len(audio_transcripts)}")
    print(f"Candidate flight groups: {len(uf.parent)}")
    print(f"Transcript conflict groups: {len(conflicts)}")

    if conflicts:
        print("\nERROR: Identical audio has conflicting transcripts.")
        print("Resolve these conflicts before creating the final dataset.")
        return

    # Build connected components.
    components = defaultdict(lambda: {
        "flights": set(),
        "audio_hashes": set(),
        "raw_records": 0,
    })

    for flight_key, hashes in flight_records.items():
        root = uf.find(flight_key)
        component = components[root]

        component["flights"].add(flight_key)
        component["audio_hashes"].update(hashes)
        component["raw_records"] += len(hashes)

    groups = list(components.values())

    print(f"Connected components: {len(groups)}")

    # Multi-trial greedy assignment.
    total_unique = sum(len(g["audio_hashes"]) for g in groups)

    targets = {
        name: total_unique * ratio
        for name, ratio in TARGET_RATIOS.items()
    }

    def objective(counts):
        return sum(
            ((counts[name] - targets[name]) / total_unique) ** 2
            for name in TARGET_RATIOS
        )

    best_assignment = None
    best_score = float("inf")

    rng = random.Random(SEED)

    for _ in range(TRIALS):
        ordered_groups = sorted(
            groups,
            key=lambda g: len(g["audio_hashes"]),
            reverse=True,
        )

        # Randomize groups of similar size between trials.
        ordered_groups = [
            group for _, group in sorted(
                enumerate(ordered_groups),
                key=lambda item: (
                    -len(item[1]["audio_hashes"]),
                    rng.random(),
                ),
            )
        ]

        assignment = {name: [] for name in TARGET_RATIOS}
        counts = {name: 0 for name in TARGET_RATIOS}

        for group in ordered_groups:
            weight = len(group["audio_hashes"])

            best_split = min(
                TARGET_RATIOS,
                key=lambda name: objective({
                    **counts,
                    name: counts[name] + weight,
                }),
            )

            assignment[best_split].append(group)
            counts[best_split] += weight

        score = objective(counts)

        if score < best_score:
            best_score = score
            best_assignment = assignment

    # Verify no flight or duplicate audio crosses splits.
    hash_splits = defaultdict(set)
    flight_splits = defaultdict(set)

    print("\n--- Split Results ---")

    for split_name, split_groups in best_assignment.items():
        unique_count = sum(
            len(group["audio_hashes"])
            for group in split_groups
        )

        raw_count = sum(
            group["raw_records"]
            for group in split_groups
        )

        ratio = unique_count / total_unique * 100

        print(f"\n{split_name.upper()}")
        print(f"  Unique audio: {unique_count}")
        print(f"  Raw records: {raw_count}")
        print(f"  Components: {len(split_groups)}")
        print(f"  Actual ratio: {ratio:.2f}%")

        for group in split_groups:
            for audio_hash in group["audio_hashes"]:
                hash_splits[audio_hash].add(split_name)

            for flight in group["flights"]:
                flight_splits[flight].add(split_name)

    duplicate_leaks = sum(
        len(splits) > 1 for splits in hash_splits.values()
    )

    flight_leaks = sum(
        len(splits) > 1 for splits in flight_splits.values()
    )

    print("\n--- Leakage Verification ---")
    print(f"Audio duplicate leaks: {duplicate_leaks}")
    print(f"Flight leaks: {flight_leaks}")

    if duplicate_leaks == 0 and flight_leaks == 0:
        print("PASS: No detected cross-split leakage.")
    else:
        print("FAIL: Cross-split leakage detected.")


if __name__ == "__main__":
    main()
