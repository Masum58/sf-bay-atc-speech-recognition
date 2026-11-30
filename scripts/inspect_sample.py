
import json
import h5py
import numpy as np

H5_PATH = "data/raw/KOAK-App/shard_0000.h5"

with h5py.File(H5_PATH, "r") as f:

    for i in range(len(f["sample_indices"])):

        if f["sample_indices"][i] == -1:
            continue

        metadata_raw = f["metadata_json"][i]

        if isinstance(metadata_raw, bytes):
            metadata_raw = metadata_raw.decode("utf-8")

        metadata = json.loads(metadata_raw)

        audio = np.asarray(f["waveforms"][i])

        print("Sample index:", i)
        print("Audio shape:", audio.shape)
        print("Audio dtype:", audio.dtype)
        print("Sample rate:", metadata.get("audio_sample_rate"))
        print("Transcript:", metadata.get("transcription_text"))
        print("Callsign:", metadata.get("callsign"))
        print("Audio duration:", len(audio) / 16000, "seconds")

        break
