# CUDA training with and without `torch.compile`

This experiment measures the cost of compiling the model's forward pass
with Inductor and the effect on subsequent training steps. It addresses
[the CUDA question in #1694](https://github.com/Nixtla/neuralforecast/issues/1694).

## Reproduce

Use a CUDA-enabled PyTorch installation on Linux or WSL2. From the
repository root, run this Bash script to capture the full matrix. Each
mode starts in a fresh process with empty Inductor, Triton and CUDA kernel
caches. Use a fresh output directory for each sweep.

```bash
set -e
uv sync --locked --group dev --python 3.11
export TORCHINDUCTOR_COMPILE_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir results
for repeat in 1 2 3; do
    modes=(eager compiled)
    if [[ $repeat == 2 ]]; then modes=(compiled eager); fi
    for model in NHITS TSMixerx PatchTST; do
        for precision in fp32 bf16; do
            for batch in 32 128; do
                for mode in "${modes[@]}"; do
                    uv run --no-sync python experiments/torch_compile_cuda/run_experiment.py \
                        --model "$model" --precision "$precision" --batch "$batch" --mode "$mode" \
                        --output "results/$model-$precision-$batch-$repeat-$mode.json"
                done
            done
        done
    done
done
```

For a quick check, run only the first pair (NHITS, FP32, batch 32).
Omit `bf16` on devices without native BF16 support. If the batch does
not fit, use `--batch 8` for both modes and label the files accordingly.

## What is timed

- Eight daily series of 512 points each come from `generate_series` with
  seed 42. The last 24 values of each series are reserved for evaluation.
  Training windows use 96 past and 24 future values from the remaining
  3,904 rows. Each TSMixerx window contains all eight series.
- Both modes start from the same seeded weights, fresh Adam state and
  precomputed batches on the GPU. Dropout is disabled. Each step includes
  zeroing gradients, the forward pass, MAE loss, backward pass and optimizer
  update. These timings exclude data loading and Lightning trainer overhead.
- Each step is synchronized. The JSON records first-step time (including
  compilation), 20 warmups and 100 measured steps. Throughput uses the
  mean measured wall time. The JSON also records CUDA event timings,
  peak allocated GPU memory, graph breaks and recompilations.
- After timing, an independent eager replay checks first-step output, loss
  and gradients. The relative L2 error limit is 0.0001 in FP32. BF16 allows
  0.05 for output and loss and 0.10 for gradients because rounding near zero
  can flip the sign of the MAE gradient. A mismatch writes the measurements
  and exits with an error. Held-out MAE uses eager FP32 evaluation of each
  run's trained weights.
- To estimate when compilation pays off, divide the extra first-step wall
  time by the mean saving per measured step, round up and add one. This
  assumes a positive steady saving. For observed cumulative time, include
  the warmups and sum the wall times up to the same step in each run.

## Results on one laptop

At 121 steps, eager finished first in every pair. Compiling the forward
pass increased steady throughput in 34 of 36 pairs, but the extra startup
time outweighed those savings. These results support keeping eager training
as the default.

This run used commit `8930db1`, an RTX 5070 Laptop GPU (8 GB, driver
621.47), Ubuntu 24.04 under WSL2, Python 3.11.18 and PyTorch 2.13.0+cu130.
Each `eager / compiled` cell shows independent medians over three runs.
The three throughput ratios compare compiled to eager **within each pair**
in run order. The independent medians can come from different pairs, as
in NHITS FP32 with 128 windows.

| Model | Precision | Windows | First step (s) | Steady windows/s | Throughput ratios by pair | Peak MiB | Held-out MAE |
|---|---|---:|---:|---:|---:|---:|---:|
| NHITS | fp32 | 32 | 16.7 / 34.8 | 1943 / 3273 | 1.29, 1.68, 1.00 | 94 / 110 | 0.2159 / 0.2076 |
| NHITS | fp32 | 128 | 16.9 / 32.5 | 7518 / 6679 | 1.71, 0.89, 1.36 | 100 / 114 | 0.1604 / 0.1524 |
| NHITS | bf16 | 32 | 17.1 / 47.0 | 1684 / 1737 | 1.57, 1.03, 1.76 | 94 / 111 | 0.2043 / 0.2328 |
| NHITS | bf16 | 128 | 16.7 / 36.7 | 7361 / 13252 | 2.04, 1.80, 1.52 | 100 / 115 | 0.1565 / 0.1548 |
| TSMixerx | fp32 | 32 | 17.2 / 42.4 | 1185 / 3034 | 4.62, 1.24, 1.21 | 84 / 114 | 0.1369 / 0.1373 |
| TSMixerx | fp32 | 128 | 16.6 / 40.6 | 10086 / 13259 | 1.40, 0.99, 1.10 | 141 / 168 | 0.1334 / 0.1336 |
| TSMixerx | bf16 | 32 | 17.0 / 40.0 | 2233 / 3289 | 3.09, 1.47, 1.45 | 83 / 113 | 0.1384 / 0.1386 |
| TSMixerx | bf16 | 128 | 17.0 / 39.4 | 9248 / 14177 | 2.61, 1.53, 1.40 | 136 / 164 | 0.1341 / 0.1342 |
| PatchTST | fp32 | 32 | 17.1 / 48.1 | 1610 / 3110 | 2.23, 1.81, 1.93 | 81 / 108 | 0.1697 / 0.1697 |
| PatchTST | fp32 | 128 | 16.9 / 47.9 | 6796 / 12498 | 1.01, 1.90, 1.71 | 115 / 137 | 0.1512 / 0.1512 |
| PatchTST | bf16 | 32 | 16.9 / 54.5 | 1450 / 2765 | 2.64, 2.30, 1.68 | 78 / 106 | 0.1643 / 0.1704 |
| PatchTST | bf16 | 128 | 17.7 / 61.1 | 5644 / 10866 | 3.02, 1.93, 1.94 | 104 / 126 | 0.1499 / 0.1494 |

- First steps took 16.3–21.7 s eager and 26.4–121.7 s compiled, including
  initialization with cold caches. Concurrent CPU work and memory
  pressure varied during the sweep. In particular, the 121.7 s cold start
  and TSMixerx's 4.62× throughput ratio occurred in the first sweep.
  Half-second GPU samples recorded software power caps and a peak of
  65.5 °C with no thermal slowdown flags.
- Cumulative time stayed higher with compilation throughout training. By
  step 121, compiled runs took 1.54–4.48 times as long as eager runs.
  The earliest extrapolated break-even was step 792.
  Extrapolations are sensitive to noise, especially near equal throughput.
- All first-step checks passed. Dynamo reported no graph breaks or
  recompilations. After training, held-out MAE changed by −0.01029 to +0.02852.
  The largest increase occurred in NHITS BF16 with 32 windows. Small initial
  differences can accumulate over training.
