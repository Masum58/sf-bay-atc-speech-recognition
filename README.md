# SF Bay ATC Speech Recognition

An experimental speech recognition project for San Francisco Bay Area air traffic control (ATC) audio. It explores dataset inspection and preparation, audio/transcript quality checks, leakage-aware train/validation/test splits, and baseline evaluation with NVIDIA Parakeet TDT 0.6B v3 and Moonshine Small Streaming.

## Project status

This is a work in progress. The current analysis covers only the `KOAK-App/shard_0000.h5` shard. Dataset preparation and a leakage-aware split have been created for that shard. One Moonshine sample has been evaluated; full test-set evaluation, the Parakeet baseline, model comparison, and fine-tuning have not yet been completed.

## Repository contents

- `scripts/` — scripts for inspecting, validating, preparing, and evaluating the dataset.
- `reports/` — project progress and analysis notes (currently in Bangla).
- `results/` — selected evaluation outputs and visualizations.

The source HDF5 shard and generated audio/data files are intentionally excluded from Git because they are large. Follow the dataset source and its terms to obtain the data: [`Lbrusset/SF_bay_voice2traj_dataset`](https://huggingface.co/datasets/Lbrusset/SF_bay_voice2traj_dataset). The project report identifies the dataset license as CC-BY-4.0; check the dataset page for current terms and attribution requirements before reuse or redistribution.

## Current data notes

For the inspected shard, the project report records 3,706 rows, of which 3,703 had valid audio; 2,663 unique audio recordings were identified. The prepared split contains 1,863 train, 400 validation, and 400 test samples. These figures describe this shard only, not the full dataset.

## Models explored

- NVIDIA Parakeet TDT 0.6B v3
- Moonshine Small Streaming

No fine-tuning has been performed yet.
