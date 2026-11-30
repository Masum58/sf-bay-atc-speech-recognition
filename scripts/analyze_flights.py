
import json
import logging
from collections import Counter
from pathlib import Path

import h5py

H5_PATH = Path("data/raw/KOAK-App/shard_0000.h5")

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)


def analyze_flights() -> None:
    if not H5_PATH.exists():
        raise FileNotFoundError(f"File not found: {H5_PATH}")

    callsigns = Counter()
    aircraft = Counter()
    flight_groups = Counter()

    with h5py.File(H5_PATH, "r") as h5_file:
        valid_samples = 0

        for i in range(len(h5_file["sample_indices"])):
            if int(h5_file["sample_indices"][i]) == -1:
                continue

            raw = h5_file["metadata_json"][i]

            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")

            metadata = json.loads(raw)

            callsign = metadata.get("callsign", "")
            icao24 = metadata.get("icao24", "")
            flight_start = metadata.get("flight_start", "")

            callsigns[callsign] += 1
            aircraft[icao24] += 1

            # Candidate grouping key, not a guaranteed unique flight ID.
            flight_key = (icao24, flight_start)
            flight_groups[flight_key] += 1

            valid_samples += 1

    logging.info("Total valid samples: %d", valid_samples)
    logging.info("Unique callsigns: %d", len(callsigns))
    logging.info("Unique aircraft identifiers: %d", len(aircraft))
    logging.info("Unique candidate flights: %d", len(flight_groups))

    logging.info("Most frequent candidate flights:")

    for key, count in flight_groups.most_common(10):
        icao24, flight_start = key
        logging.info(
            "ICAO24: %s | Flight start: %s | Samples: %d",
            icao24,
            flight_start,
            count,
        )


if __name__ == "__main__":
    analyze_flights()
