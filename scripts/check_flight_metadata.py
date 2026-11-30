import json
import logging
from pathlib import Path

import h5py

H5_PATH = Path("data/raw/KOAK-App/shard_0000.h5")

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)


def main() -> None:
    if not H5_PATH.exists():
        raise FileNotFoundError(f"File not found: {H5_PATH}")

    total = 0
    valid = 0
    missing_icao24 = 0
    missing_flight_start = 0
    missing_both = 0
    complete = 0

    with h5py.File(H5_PATH, "r") as h5_file:
        total = len(h5_file["sample_indices"])

        for i in range(total):
            sample_index = int(h5_file["sample_indices"][i])

            if sample_index == -1:
                continue

            metadata = h5_file["metadata_json"][i]

            if isinstance(metadata, bytes):
                metadata = metadata.decode("utf-8")

            metadata = json.loads(metadata)

            icao24 = metadata.get("icao24")
            flight_start = metadata.get("flight_start")

            missing_icao = icao24 is None or not str(icao24).strip()
            missing_flight = (
                flight_start is None
                or not str(flight_start).strip()
            )

            valid += 1

            if missing_icao:
                missing_icao24 += 1

            if missing_flight:
                missing_flight_start += 1

            if missing_icao and missing_flight:
                missing_both += 1

            if not missing_icao and not missing_flight:
                complete += 1

    logging.info("Total HDF5 rows: %d", total)
    logging.info("Valid sample indices: %d", valid)
    logging.info("Missing icao24: %d", missing_icao24)
    logging.info("Missing flight_start: %d", missing_flight_start)
    logging.info("Missing both: %d", missing_both)
    logging.info("Both fields available: %d", complete)


if __name__ == "__main__":
    main()
