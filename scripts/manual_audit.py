
import csv
import hashlib
import json
import random
import wave
from pathlib import Path

import h5py
import numpy as np


HDF5_PATH = Path("data/raw/KOAK-App/shard_0000.h5")
OUTPUT_DIR = Path("data/processed/manual_audit")
AUDIO_DIR = OUTPUT_DIR / "audio"

SAMPLE_COUNT = 20
RANDOM_SEED = 42


def main() -> None:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    candidates = []
    seen_hashes = set()
    empty_audio_count = 0
    empty_transcript_count = 0

    with h5py.File(HDF5_PATH, "r") as h5_file:
        for position in range(len(h5_file["waveforms"])):
            audio = np.asarray(h5_file["waveforms"][position], dtype=np.int16)

            if audio.size == 0:
                empty_audio_count += 1
                continue

            metadata = json.loads(
                h5_file["metadata_json"][position]
            )

            transcript = metadata.get("transcription_text", "").strip()

            if not transcript:
                empty_transcript_count += 1
                continue

            audio_hash = hashlib.sha256(audio.tobytes()).hexdigest()

            if audio_hash in seen_hashes:
                continue

            seen_hashes.add(audio_hash)

            candidates.append({
                "position": position,
                "sample_index": int(h5_file["sample_indices"][position]),
                "audio": audio,
                "transcript": transcript,
                "callsign": metadata.get("callsign", ""),
                "icao24": metadata.get("icao24", ""),
                "sample_rate": int(metadata.get("audio_sample_rate", 16000)),
            })

    rng = random.Random(RANDOM_SEED)
    selected = rng.sample(
        candidates,
        min(SAMPLE_COUNT, len(candidates))
    )

    manifest_path = OUTPUT_DIR / "audit_manifest.csv"

    with manifest_path.open("w", newline="", encoding="utf-8") as csv_file:
        fieldnames = [
            "position",
            "sample_index",
            "audio_file",
            "callsign",
            "icao24",
            "duration_seconds",
            "transcript",
        ]

        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        for item in selected:
            filename = f"position_{item['position']:05d}.wav"
            audio_path = AUDIO_DIR / filename

            with wave.open(str(audio_path), "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(item["sample_rate"])
                wav_file.writeframes(item["audio"].tobytes())

            duration = len(item["audio"]) / item["sample_rate"]

            writer.writerow({
                "position": item["position"],
                "sample_index": item["sample_index"],
                "audio_file": str(audio_path),
                "callsign": item["callsign"],
                "icao24": item["icao24"],
                "duration_seconds": round(duration, 2),
                "transcript": item["transcript"],
            })

    print(f"Unique valid audio candidates: {len(candidates)}")
    print(f"Empty audio records skipped: {empty_audio_count}")
    print(f"Empty transcript records skipped: {empty_transcript_count}")
    print(f"Samples extracted: {len(selected)}")
    print(f"Manifest saved: {manifest_path}")
    print(f"Audio folder: {AUDIO_DIR}")


if __name__ == "__main__":
    main()
