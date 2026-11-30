
import csv
import logging
import wave
from pathlib import Path

DATA_DIR = Path("data/processed")
AUDIO_DIR = DATA_DIR / "audio"
CSV_PATH = DATA_DIR / "transcripts.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)

def validate_dataset() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    total = 0
    valid = 0
    invalid = 0
    missing_audio = 0

    with CSV_PATH.open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            total += 1

            audio_path = AUDIO_DIR / row["audio_file"]
            transcript = row["transcript"].strip()

            if not audio_path.exists():
                missing_audio += 1
                invalid += 1
                continue

            if not transcript:
                invalid += 1
                continue

            try:
                with wave.open(str(audio_path), "rb") as audio:
                    channels = audio.getnchannels()
                    sample_rate = audio.getframerate()
                    frames = audio.getnframes()
                    sample_width = audio.getsampwidth()

                    duration = frames / sample_rate

                    if channels != 1 or sample_rate != 16000:
                        invalid += 1
                        continue

                    if duration <= 0 or sample_width != 2:
                        invalid += 1
                        continue

                    valid += 1

            except (wave.Error, OSError) as exc:
                logging.warning(
                    "Invalid audio %s: %s",
                    audio_path.name,
                    exc,
                )
                invalid += 1

    logging.info("Total samples: %d", total)
    logging.info("Valid samples: %d", valid)
    logging.info("Invalid samples: %d", invalid)
    logging.info("Missing audio files: %d", missing_audio)


if __name__ == "__main__":
    validate_dataset()
