# Run record

Successful run id: `20261216T183547Z`.
Archive sha256: `3f178d95b319db8c0380b00c88e41a597b3aaee8d28620d7d9f6931e82b53e61`.

## Model

- Checkpoint: `thinkingmachines/TML-d24-varloop-research`
- 24-layer decoder. The middle block is layers 6–17 (`loop_layer_index_start=6`, `loop_layer_index_end=18`).
- The checkpoint stores the pass count in `text_config.loop_config.num_passes` (default 3). The run loads the weights once, then sets `loop_num_passes` on the live config for passes 1, 2, 3, 4, and 5.
- Quantization in the config is `modelopt` / `NVFP4`. Transformers 5.27 does not apply that quantizer, so the weights loaded at full size. That is why the GPU is an 80 GB card.
- `use_kernels=False`. On CUDA 13 the run patches the MoE bandwidth probe, because `memory_clock_rate` is gone. The patch selects grouped GEMM. It does not change the math.

## Machine

- Runpod pod `0cjf24ftevb96l`, secure cloud, data center `EUR-IS-1`
- GPU: 1× NVIDIA A100-SXM4-80GB, catalog price $2.19 per hour
- Host CUDA 13.2. Image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`
- Created `2026-12-16T18:01:01Z`. Weights for this run loaded at `2026-12-16T18:35:47Z` (53 seconds, cache already warm).
- Pass 5 finished at `2026-12-16T20:14Z`. The pod was terminated after the archive was copied locally, around 20:40 UTC. The 50 GB network volume `clcc67vsva` was deleted in the same step.
- After that, the account listed no pods and no network volumes.

## Time per pass

| Pass | Seconds | Layer visits | Hook difference |
|---|---:|---:|---:|
| 1 | 513 | 24 | 0 |
| 2 | 851 | 36 | 0 |
| 3 | 1169 | 48 | 0 |
| 4 | 1508 | 60 | 0 |
| 5 | 1801 | 72 | 0 |

The process was `python3 -u run_experiment.py --data data/dataset.jsonl --gen-n 40 --hook-check --passes 1 2 3 4 5`. `analyze.py` ran on CPU after pass 5, on the saved residuals. It does not need the GPU.

## What was saved

- `results/answers_P1.jsonl` … `answers_P5.jsonl` — 120 rows each, 40 with a greedy answer
- `results/residuals_P1.npz` … `residuals_P5.npz`
- `results/hook_check_P1.json` … `hook_check_P5.json`
- `results/summary.json` and `results/summary.md` — probe tables
- `logs/run.log` and `logs/analyze.txt`
- `data/dataset.jsonl` — 120 examples

## Charges

Posted for this pod through `2026-12-16T20:00Z`: GPU $3.5864, container disk $0.0093, total $3.5957. The volume posted $0.0125 over the same window. The hour from 20:00 UTC until termination had not appeared in the hourly bill at deletion. Prepaid balance after cleanup: $1.11. No pod and no volume remain, so the $2.19 hourly GPU charge and the $4.50 monthly volume charge have both stopped.

An earlier attempt the same day, pod `lwokhpfooh25k1` and volume `y9ybgcklof`, was stopped before any model answers were saved. That attempt posted $3.5356 and those resources were deleted. It is not part of `results/`.
