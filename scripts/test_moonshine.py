
from pathlib import Path

import numpy as np
import soundfile as sf
from moonshine_voice import Transcriber, ModelArch, get_model_for_language


def main() -> None:
    audio_path = Path("data/processed/audio/sample_000000.wav")

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    model_path, model_arch = get_model_for_language(
        "en",
        wanted_model_arch=ModelArch.SMALL_STREAMING,
    )

    transcriber = Transcriber(
        model_path=model_path,
        model_arch=model_arch,
    )

    audio, sample_rate = sf.read(audio_path, dtype="float32")

    if audio.ndim != 1:
        raise ValueError("Expected mono audio.")

    audio_data = np.clip(audio, -1.0, 1.0).tolist()

    result = transcriber.transcribe_without_streaming(
        audio_data=audio_data,
        sample_rate=sample_rate,
    )

    print("\nMoonshine Transcription:")
    print(result)


if __name__ == "__main__":
    main()
