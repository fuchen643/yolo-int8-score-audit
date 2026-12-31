# YOLO INT8 score audit

A detector can return a correctly shaped tensor even when a shared output scale rounds every class score to zero. A second failure is less obvious: some scores survive, but they all have the same value. This repository provides an executable example of both effects and code for offline evaluation of detector records.

## Run the public example

Only Python 3.8+ is needed. From the repository root:

```sh
python -I score_grid.py
python -I test_score_grid.py
```

The example enumerates all 256 signed input codes at three synthetic output scales. It does not load a model, images or empirical results.

```text
S=4: erased; positive offsets = []
S=1: one positive level; positive offsets = [1]
S=1/4: outside strict intervals; positive offsets = [1, 2, 3, 4]
```

The class branch has zero point −128, positive step `s` and largest representable score `M = 255s`. With nearest rounding to a shared step `S`, consider `r = 2M/S`. If `r < 1`, every score is below the first half-step. If `1 < r < 3`, the maximum crosses the first half-step but not the second. Any score surviving that conversion occupies the first positive level, assuming the destination has positive headroom. A particular batch need not reach it. The test deliberately leaves `r = 1` and `r = 3` unclassified. It does not diagnose earlier graph operations or predict AP.

### Optional CPU operator check

In a separate environment compatible with the reference versions (Python 3.8.7, NumPy 1.24.4, ONNX 1.17.0, ONNX Runtime 1.19.2):

```sh
python -m pip install -r requirements.txt
python -I score_grid.py --ort
```

This also compares the exact reference calculation with 768 output codes from three in-memory `com.microsoft::QLinearConcat` CPU graphs. The test uses synthetic inputs only. It is not YOLO inference.

## Offline replay with separately held records

The `replay/` scripts require a matching, separately obtained `Review_data` directory. **The repository does not include the study records, photographs, annotations, weights, manuscript or training pipeline.** Permission for public redistribution of source-dependent records has not been verified. The public example above is self-contained; the empirical AP and timing results cannot be recovered from this repository alone.

If you have authorized access, extract the records outside the clone. Set `REVIEW_DATA_DIR` to the directory containing `design.json` and `sampling.npz`. Do not place the records under version control. Run from the repository root, with assertions enabled:

```sh
# POSIX shell; in PowerShell use $env:REVIEW_DATA_DIR = 'C:/path/to/Review_data'
export REVIEW_DATA_DIR=/path/to/Review_data
python -I replay/replay_preflight.py
python -I replay/replay_audit.py --tables
python -I replay/replay_review.py --bootstrap --sensitivity --kernel
python -I replay/replay_followup.py
python -I replay/neuro_grid.py
```

- `replay_preflight.py` checks recorded split membership, training-only calibration indices and two FP16 threshold events.
- `replay_audit.py` uses `replay_screening.py` to verify exclusion rules and paired samples. It also checks FP16 scores, counts and match flags.
- `replay_review.py` integrates precision–recall curves, checks score grids and resamples groups. The pinned NumPy version matters because quicksort need not preserve equal-score order.
- `replay_followup.py` summarizes stored COCO precision arrays and recorded CPU timings. It does not rerun the benchmark.
- `neuro_grid.py` checks the operator settings in the separate records; `score_grid.py --ort` uses its kernel helper independently.

The empirical replay starts after screening, inference and matching. It cannot verify the original annotations, regenerate image-level detections or independently establish generalization to other datasets.
