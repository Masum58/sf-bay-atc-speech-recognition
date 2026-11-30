from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
import soundfile as sf

from moonshine_voice import (
    ModelArch,
    Transcriber,
    get_model_for_language,
)


PROJECT_DIR = Path.cwd()
TEST_CSV = PROJECT_DIR / "data/processed/cleaned/test.csv"
OUTPUT_DIR = PROJECT_DIR / "results"
OUTPUT_CSV = OUTPUT_DIR / "moonshine_test_predictions.csv"


def normalize(text: str) -> list[str]:
    """Normalize text while preserving decimal numbers."""
    text = text.lower()
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = text.replace("-", " ")
    text = re.sub(r"(?<!\d)\.(?!\d)", " ", text)
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text)


def calculate_errors(reference: list[str], prediction: list[str]):
    """Return substitution, deletion and insertion counts."""
    n, m = len(reference), len(prediction)

    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if reference[i - 1] == prediction[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j - 1] + cost,
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
            )

    substitutions = deletions = insertions = 0
    i, j = n, m

    while i > 0 or j > 0:
        if (
            i > 0
            and j > 0
            and reference[i - 1] == prediction[j - 1]
            and dp[i][j] == dp[i - 1][j - 1]
        ):
            i -= 1
            j -= 1
        elif (
            i > 0
            and j > 0
            and dp[i][j] == dp[i - 1][j - 1] + 1
        ):
            substitutions += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            deletions += 1
            i -= 1
        else:
            insertions += 1
            j -= 1

    return substitutions, deletions, insertions


def clean_prediction(result) -> str:
    """Remove Moonshine timestamps from its printed transcript."""
    lines = str(result).splitlines()
    cleaned_lines = []

    for line in lines:
        line = re.sub(r"^\s*\[\d+(?:\.\d+)?s\]\s*", "", line)
        if line.strip():
            cleaned_lines.append(line.strip())

    return " ".join(cleaned_lines)


def main() -> None:
    if not TEST_CSV.exists():
        raise FileNotFoundError(f"Test CSV not found: {TEST_CSV}")

    df = pd.read_csv(TEST_CSV)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load model once, then reuse it for all audio files.
    print("Loading Moonshine Small Streaming model...")

    model_path, model_arch = get_model_for_language(
        "en",
        wanted_model_arch=ModelArch.SMALL_STREAMING,
    )

    transcriber = Transcriber(
        model_path=model_path,
        model_arch=model_arch,
    )

    print("Model loaded successfully.")
    print(f"Total test samples: {len(df)}")

    # Resume previously completed samples.
    if OUTPUT_CSV.exists():
        previous = pd.read_csv(OUTPUT_CSV)
        completed = set(
            previous.loc[
                previous["status"] == "success", "audio_hash"
            ].astype(str)
        )
        records = previous.to_dict("records")
    else:
        completed = set()
        records = []

    for index, row in df.iterrows():
        audio_hash = str(row["audio_hash"])

        if audio_hash in completed:
            continue

        audio_path = PROJECT_DIR / str(row["audio_file"])
        reference = str(row["transcript"])

        start_time = time.perf_counter()

        try:
            if not audio_path.exists():
                raise FileNotFoundError(f"Audio not found: {audio_path}")

            audio, sample_rate = sf.read(
                audio_path,
                dtype="float32",
            )

            if audio.ndim != 1:
                raise ValueError("Expected mono audio.")

            audio_data = np.clip(audio, -1.0, 1.0).tolist()

            result = transcriber.transcribe_without_streaming(
                audio_data=audio_data,
                sample_rate=sample_rate,
            )

            prediction = clean_prediction(result)

            ref_tokens = normalize(reference)
            hyp_tokens = normalize(prediction)

            substitutions, deletions, insertions = calculate_errors(
                ref_tokens,
                hyp_tokens,
            )

            errors = substitutions + deletions + insertions
            wer = errors / len(ref_tokens) if ref_tokens else 0.0

            record = {
                "sample_index": row["sample_index"],
                "audio_hash": audio_hash,
                "audio_file": row["audio_file"],
                "reference": reference,
                "prediction": prediction,
                "reference_words": len(ref_tokens),
                "substitutions": substitutions,
                "deletions": deletions,
                "insertions": insertions,
                "wer": wer,
                "latency_seconds": time.perf_counter() - start_time,
                "status": "success",
                "error": "",
            }

            completed.add(audio_hash)

        except Exception as exc:
            record = {
                "sample_index": row["sample_index"],
                "audio_hash": audio_hash,
                "audio_file": row["audio_file"],
                "reference": reference,
                "prediction": "",
                "reference_words": 0,
                "substitutions": 0,
                "deletions": 0,
                "insertions": 0,
                "wer": None,
                "latency_seconds": time.perf_counter() - start_time,
                "status": "error",
                "error": str(exc),
            }

        records.append(record)

        # Save after every sample, so progress is not lost.
        pd.DataFrame(records).to_csv(OUTPUT_CSV, index=False)

        print(
            f"[{index + 1}/{len(df)}] "
            f"Status: {record['status']} | "
            f"WER: {record['wer'] if record['wer'] is not None else 'N/A'}"
        )

    results = pd.DataFrame(records)
    successful = results[results["status"] == "success"].copy()

    total_words = successful["reference_words"].sum()
    total_errors = (
        successful["substitutions"].sum()
        + successful["deletions"].sum()
        + successful["insertions"].sum()
    )

    aggregate_wer = (
        total_errors / total_words if total_words else 0.0
    )

    print("\n========== MOONSHINE EVALUATION ==========")
    print(f"Total test samples: {len(df)}")
    print(f"Successful samples: {len(successful)}")
    print(f"Failed samples: {len(df) - len(successful)}")
    print(f"Total reference words: {total_words}")
    print(f"Total edit errors: {total_errors}")
    print(f"Aggregate WER: {aggregate_wer * 100:.2f}%")
    print(f"\nResults saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
