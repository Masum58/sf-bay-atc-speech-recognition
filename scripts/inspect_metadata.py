
import json
import h5py
from pathlib import Path

H5_PATH = Path("data/raw/KOAK-App/shard_0000.h5")

def inspect_metadata() -> None:
    with h5py.File(H5_PATH, "r") as h5_file:
        shown = 0

        for i in range(len(h5_file["sample_indices"])):
            if int(h5_file["sample_indices"][i]) == -1:
                continue

            raw = h5_file["metadata_json"][i]

            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")

            metadata = json.loads(raw)

            print(f"\n--- SAMPLE {i} ---")

            # Print all available metadata field names
            print("Available keys:", list(metadata.keys()))

            # Print selected useful fields
            fields = [
                "sample_index",
                "source_frequency",
                "icao24",
                "callsign",
                "flight_start",
                "flight_end",
                "phrase_start",
                "phrase_end",
                "phrase_duration",
                "transcription_text",
            ]

            for field in fields:
                if field in metadata:
                    print(f"{field}: {metadata[field]}")

            shown += 1

            if shown >= 5:
                break


if __name__ == "__main__":
    inspect_metadata()
