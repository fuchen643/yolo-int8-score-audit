"""Offline checks of screening records and the two FP16 runs. Use Python 3.8.7 with NumPy 1.24.4."""

import csv, json, sys, os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
import replay_review as rr
from replay_screening import main as check_screen

here = rr.BASE
base = here / "audit"
read = lambda name: json.loads((base / name).read_text(encoding="utf8"))


def csvrows(f):
    with f.open(encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def main():
    if np.__version__ != "1.24.4":
        raise RuntimeError(
            "Exact tie ordering requires NumPy 1.24.4. Use a separate reference environment, not a system downgrade."
        )
    check_screen()
    audit = csvrows(base / "image_audit.csv")
    pairs = csvrows(base / "pair_distances.csv")
    arch = csvrows(here / "screening/pairs_le10.csv")
    assert len(pairs) == len(arch) == 145
    for x in pairs:
        assert min(int(v) for v in list(x.values())[5:]) == int(x["min_bits"])
    assert {tuple(list(x.values())[:5]) for x in pairs} == {
        tuple(x.values()) for x in arch
    }
    flags = csvrows(here / "screening/screening.csv")
    assert len(flags) == len(audit) == 339
    near_groups = {int(f["group"]) for f in flags if f["near"] == "1"}
    for j, (f, a) in enumerate(zip(flags, audit)):
        assert int(a["image"]) == j and all(
            a[k] == f[k] for k in ["class_id", "unique_boxes", "group"]
        )
        near = min(int(a["min_train_bits"]), int(a["min_val_bits"])) <= 6
        health = f["health"] == "1"
        assert [
            int(a[k])
            for k in [
                "exclude_s2_near",
                "exclude_s2_health",
                "exclude_s2_near_group",
                "exclude_s2_union",
                "exclude_s12_group",
            ]
        ] == [
            near,
            health,
            int(f["group"]) in near_groups,
            near or health,
            int(f["excluded_group"]),
        ]
        sub = [
            x
            for x in pairs
            if x["right_split"] == "test" and int(x["right_index"]) == j
        ]
        assert int(a["pairs_le6"]) == sum(int(x["min_bits"]) <= 6 for x in sub)
        for split in ("train", "val"):
            low = min(
                [int(x["min_bits"]) for x in sub if x["left_split"] == split] + [11]
            )
            assert min(int(a["min_" + split + "_bits"]), 11) == low
    h = [x for x in audit if x["exclude_s2_health"] == "1"]
    assert (
        len(h) == 49
        and all(x["class_id"] == "0" for x in h)
        and sum(int(x["unique_boxes"]) for x in h) == 52
    )
    high = [
        i for i, x in enumerate(audit) if float(x["max_same_class_iou"] or 0) >= 0.95
    ]
    assert len(high) == 3
    keep = np.ones(339, int)
    keep[high] = 0
    for k in ["11fp", "11fix"]:
        print("Descriptive only, excluding 3 overlap flags", k, rr.ap(rr.get(k), keep))
    trace = read("fp16_trace.json")
    i = trace["index"]
    assert 0 <= i < len(audit) and 0 <= trace["candidate"] < 8400
    assert (
        trace["5"]["score"] > 0.001 > trace["6"]["score"]
        and trace["5t_with_6t_score_only"] == 7
        and trace["6t_with_5t_score_only"] == 8
    )
    calls = [c for c in csvrows(here / "calls.csv") if c["model"] == "11half"]
    assert len(calls) == 990
    counts = []
    values = {}
    records = {}
    for n in [5, 6]:
        meta = read("fp16_%dt.json" % n)
        assert (
            len(set(meta["target_repeats"])) == 1 and len(meta["target_repeats"]) == 3
        )
        with np.load(base / ("fp16_%dt.npz" % n), allow_pickle=False) as z:
            x = tuple(z[k] for k in ("image", "score", "category", "hit"))
        if n == 5:
            assert all(np.array_equal(a, b) for a, b in zip(x, rr.get("11half")))
        counts.append(np.bincount(x[0], minlength=339))
        np.testing.assert_array_equal(counts[-1], meta["counts"])
        records[n] = x
        obs = rr.ap(x)
        values[n] = obs
        np.testing.assert_allclose(
            obs,
            [meta["metrics"][k] for k in ("mAP50", "mAP75", "mAP5095")],
            rtol=0,
            atol=1e-10,
        )
        assert [
            int(c["image"])
            for c in calls
            if int(c["detections"]) != counts[-1][int(c["image"])]
        ] == ([i] * 3 if n == 5 else [])
        print(
            n,
            "threads",
            len(x[0]),
            "detections; AP50 AP75 AP50-95",
            obs,
            "stable",
            rr.ap(x, mode="stable"),
        )
    assert np.flatnonzero(counts[0] != counts[1]).tolist() == [i]
    five, six = records[5], records[6]
    assert all(
        np.array_equal(x[five[0] == i][:-1], y[six[0] == i]) for x, y in zip(five, six)
    )
    last = np.flatnonzero(five[0] == i)[-1]
    assert not five[3][last].any() and five[1][last] == trace["5"]["score"]
    reduced = tuple(np.delete(x, last, axis=0) for x in five)
    np.testing.assert_array_equal(
        rr.ap(reduced, mode="stable"), rr.ap(five, mode="stable")
    )
    print("6t minus 5t AP:", values[6] - values[5])
    print(
        "Five threads minus one unmatched detection, change in AP:",
        rr.ap(reduced) - values[5],
    )
    print(
        "PASS: 339 test decisions, 145 pair minima, 49 filename flags, 990 benchmark counts, two FP16 AP triples."
    )


if __name__ == "__main__":
    main()
