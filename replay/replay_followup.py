"""Offline review of Tables S14 and S15. Run python -I replay_followup.py with REVIEW_DATA_DIR set.
Requires NumPy 1.24.4. Inputs are derived precision and match records, not images.
"""

from pathlib import Path
import csv, sys, statistics, random
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
import replay_review as apple

d = apple.BASE / "followup"


def rows(file):
    with (d / file).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check():
    ids = [int(r["image_id"]) for r in rows("val2017_ids.csv")]
    assert len(ids) == len(set(ids)) == 5000
    report = {r["model"]: r for r in rows("val2017_results.csv")}
    data = rows("category_ap.csv")
    assert len(data) == 480
    baselines = ["yolo11n", "yolov8n"]
    graphs = [k + s for k in baselines for s in ("", "_int8", "_repair")]
    assert set(report) == set(graphs)
    by_class = {}
    overall = {}
    for k in graphs:
        v = report[k]
        assert int(v["n"]) == 5000 and int(v["score_count"]) == 5000 * 80 * 8400
        assert (
            v["pilot_equal_detections"] == "True"
            and int(v["pilot_changed_summaries"]) == 0
        )
        with np.load(d / (k + "_precision.npz"), allow_pickle=False) as f:
            pr = f["precision"]
            cats = list(f["categories"])
            assert f["key"].item() == v["key"]
        assert (
            pr.shape == (80, 10, 101)
            and np.isfinite(pr).all()
            and pr.min() >= 0
            and pr.max() <= 1
        )
        expected = {
            int(r["category"]): float(r["AP50_95"]) for r in data if r["model"] == k
        }
        assert len(expected) == 80 and cats == sorted(expected)
        by_class[k] = pr.mean(axis=(1, 2))
        overall[k] = np.array([pr[:, 0].mean(), pr[:, 5].mean(), pr.mean()])
        np.testing.assert_allclose(
            by_class[k], [expected[c] for c in cats], rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            overall[k],
            [float(v[x]) for x in ("mAP50", "mAP75", "mAP50_95")],
            rtol=0,
            atol=1e-12,
        )
        if k.endswith("_int8"):
            assert not pr.any() and int(v["nonzero"]) == int(v["detections"]) == 0
        else:
            assert int(v["images_nonzero"]) == 5000
        print("S14", k, "AP50 AP75 AP50-95", overall[k])
    import json

    params = json.loads((d / "coco_scales.json").read_text("utf8"))
    for k in baselines:
        q = params[k]
        x = (np.arange(-128, 128) - q["class_zp"]) * q["class_scale"]
        ratio = 2 * x.max() / q["S"]
        assert (
            abs(ratio - q["ratio"]) < 1e-12
            and ratio < 1
            and (np.rint(x / q["S"]) == 0).all()
        )
        delta = by_class[k] - by_class[k + "_repair"]
        ratio = overall[k + "_repair"] / overall[k]
        assert np.all(delta > 0)
        print(
            k,
            "lower in",
            int((delta > 0).sum()),
            "categories, median AP gap",
            np.median(delta),
            "fractions of FP32",
            ratio,
        )
    trials = rows("calls_6t.csv")
    assert len(trials) == 2970
    summaries = rows("summary_6t.csv")
    assert len(summaries) == 3
    for k, v in zip(["11fp", "11wqdq", "11wop"], summaries):
        with np.load(d / (k + ".npz"), allow_pickle=False) as f:
            records = tuple(f[t] for t in ("image", "score", "category", "hit"))
        np.testing.assert_allclose(
            apple.ap(records),
            [float(v[t]) for t in ("AP50_6t", "AP75_6t", "AP50_95_6t")],
            rtol=0,
            atol=1e-10,
        )
        calls = []
        counts = np.bincount(records[0].astype(int), minlength=339)
        for j in range(3):
            block = [t for t in trials if t["key"] == k and int(t["round"]) == j]
            assert [int(t["n"]) for t in block] == list(range(-30, 300))
            assert [int(t["image_index"]) for t in block] == random.Random(
                2026 + j
            ).sample(range(339), 330)
            assert all(
                counts[int(t["image_index"])] == int(t["detections"]) for t in block
            )
            timed = block[30:]
            calls += timed
            assert (
                abs(
                    statistics.median(float(t["run_ms"]) for t in timed)
                    - float(v[f"round_{j + 1}_run_median_ms"])
                )
                < 1e-8
            )
        for field, summary in [
            ("run_ms", "run_median_ms"),
            ("total_ms", "e2e_median_ms"),
        ]:
            assert (
                abs(
                    statistics.median(float(t[field]) for t in calls)
                    - float(v[summary])
                )
                < 1e-8
            )
        print(
            "S15",
            k,
            "model and end-to-end medians",
            v["run_median_ms"],
            v["e2e_median_ms"],
        )
    print(
        "PASS: 480 category AP values, 18 overall COCO metrics, 9 apple follow-up AP values and 2,700 timed calls."
    )


if __name__ == "__main__":
    check()
