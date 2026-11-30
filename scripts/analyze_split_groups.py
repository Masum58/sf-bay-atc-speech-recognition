import hashlib
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np

H5_PATH = Path("data/raw/KOAK-App/shard_0000.h5")

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)


class UnionFind:
    def __init__(self):
        self.parent = {}
        self.rank = {}

    def add(self, item):
        if item not in self.parent:
            self.parent[item] = item
            self.rank[item] = 0

    def find(self, item):
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, a, b):
        root_a = self.find(a)
        root_b = self.find(b)

        if root_a == root_b:
            return

        if self.rank[root_a] < self.rank[root_b]:
            root_a, root_b = root_b, root_a

        self.parent[root_b] = root_a

        if self.rank[root_a] == self.rank[root_b]:
            self.rank[root_a] += 1


def main():
    if not H5_PATH.exists():
        raise FileNotFoundError(H5_PATH)

    uf = UnionFind()
    flight_to_samples = defaultdict(list)

    valid_records = 0
    empty_audio = 0
    audio_hash_to_sample = {}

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

            uf.add(flight_key)

            if audio_hash in audio_hash_to_sample:
                uf.union(
                    flight_key,
                    audio_hash_to_sample[audio_hash],
                )
            else:
                audio_hash_to_sample[audio_hash] = flight_key

            flight_to_samples[flight_key].append(sample_index)
            valid_records += 1

    component_flights = defaultdict(set)

    for flight_key in flight_to_samples:
        root = uf.find(flight_key)
        component_flights[root].add(flight_key)

    component_samples = Counter()

    for flight_key, sample_indices in flight_to_samples.items():
        root = uf.find(flight_key)
        component_samples[root] += len(sample_indices)

    sizes = sorted(
        component_samples.values(),
        reverse=True,
    )

    logging.info("Valid audio records: %d", valid_records)
    logging.info("Empty audio records: %d", empty_audio)
    logging.info("Unique flight groups: %d", len(flight_to_samples))
    logging.info("Connected components: %d", len(sizes))
    logging.info("Largest component (samples): %d", sizes[0])
    logging.info("Smallest component (samples): %d", sizes[-1])
    logging.info("Average component size: %.2f", sum(sizes) / len(sizes))
    logging.info("Top 10 component sizes: %s", sizes[:10])


if __name__ == "__main__":
    main()
