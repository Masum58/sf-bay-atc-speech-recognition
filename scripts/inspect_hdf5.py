
import h5py

H5_PATH = "data/raw/KOAK-App/shard_0000.h5"

with h5py.File(H5_PATH, "r") as f:

    print("Available datasets:")

    for key in f.keys():
        dataset = f[key]

        print(
            f"Name: {key}, "
            f"Shape: {dataset.shape}, "
            f"Dtype: {dataset.dtype}"
        )
