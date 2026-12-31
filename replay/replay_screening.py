"""Offline verification of the two apple exclusion analyses. Python 3.8.7, NumPy 1.24.4.
Use python -I replay_screening.py --tables for the 1,000 repeated draws per design.
The pair list is an input. Rebuilding it from pixels requires the separately held images.
"""

import os, sys, csv, json, itertools
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
import replay_review as rr

root = rr.BASE


def load(name):
    with (root / "screening" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def cell(x):
    return ("%.4f" % x).replace("-", "−")


def interval(x):
    a, b = np.percentile(x, [2.5, 97.5])
    return f"{cell(np.median(x))} [{cell(a)}, {cell(b)}]"


def main():
    t = load("screening.csv")
    p = load("pairs_le10.csv")
    n = 339
    assert [int(x["image"]) for x in t] == list(range(n))
    group = np.array([int(x["group"]) for x in t])
    cls = np.array([int(x["class_id"]) for x in t])
    assert np.array_equal(group, rr.cluster)
    assert np.array_equal(
        rr.target.sum(1), [int(x["unique_boxes"]) for x in t]
    ) and np.array_equal(rr.target.argmax(1), cls)
    assert (
        len(p) == 145
        and len(
            {
                tuple(
                    x[k]
                    for k in ("left_split", "left_index", "right_split", "right_index")
                )
                for x in p
            }
        )
        == 145
    )
    splits = {"train": 1563, "val": 328, "test": 339}
    for x in p:
        assert 0 <= int(x["min_bits"]) <= 10 and (
            x["left_split"],
            x["right_split"],
        ) in list(itertools.combinations(splits, 2))
        for side in ("left", "right"):
            assert 0 <= int(x[side + "_index"]) < splits[x[side + "_split"]]
    near_pairs = [x for x in p if int(x["min_bits"]) <= 6]
    assert len(near_pairs) == 45
    counts = [
        sum((x["left_split"], x["right_split"]) == pair for x in near_pairs)
        for pair in itertools.combinations(splits, 2)
    ]
    assert counts == [12, 31, 2]
    near = np.zeros(n, bool)
    near[[int(x["right_index"]) for x in near_pairs if x["right_split"] == "test"]] = (
        True
    )
    health = np.array([int(x["health"]) for x in t], bool)
    assert np.array_equal(near, [int(x["near"]) for x in t])
    both = near & health
    union = near | health
    gn = set(group[near])
    gh = set(group[health])
    drop = np.isin(group, sorted(gn | gh))
    assert np.array_equal(drop, [int(x["excluded_group"]) for x in t])
    assert (near.sum(), health.sum(), both.sum(), union.sum(), drop.sum()) == (
        19,
        49,
        10,
        58,
        61,
    )
    assert (len(gn), len(gh), len(gn & gh), len(gn | gh)) == (17, 49, 10, 56)
    assert (
        np.array_equal(np.bincount(cls[near], minlength=4), [16, 0, 0, 3])
        and (cls[health] == 0).all()
    )
    assert (
        len(set(group[cls == 3][near[cls == 3]])) == 1
        and (cls[drop & ~union] == 3).all()
    )
    print("Cross-split pairs at <=6 bits: train-val 12, train-test 31, val-test 2.")
    print("Images: 19 + 49 - 10 = 58 flagged. 339 - 58 = 281 in the S2 union row.")
    print(
        "Groups: 17 + 49 - 10 = 56 excluded. 241 - 56 = 185. These 56 groups contain 61 images, leaving 278 eligible."
    )
    ref = json.loads(
        (root / "screening" / "published_tables.json").read_text(encoding="utf8")
    )
    for i, exclude in enumerate([near, np.isin(group, sorted(gn)), health, union]):
        keep = (~exclude).astype(int)
        metrics = []
        for k in ("11fp", "11fix"):
            metrics.extend([cell(x) for x in rr.ap(rr.get(k), keep)[[0, 2]]])
        actual = [str(keep.sum()), str(int(keep @ rr.target.sum(1)))] + metrics
        assert actual == ref["S2"][i][1:], (i, actual, ref["S2"][i])
    print(
        "S2: all four rows checked, including test-image counts, box counts and 16 AP entries."
    )
    rng = np.random.default_rng(20261227)
    draws = np.zeros((1000, n), np.int8)
    for g in sorted(set(group)):
        indices = np.flatnonzero(group == g)
        draws[np.arange(1000), rng.choice(indices, size=1000)] = 1
    restricted = draws * (~drop)
    assert np.array_equal(draws, rr.variants) and np.array_equal(
        restricted, rr.screened
    )
    for masks, expected in [(draws, [75, 75, 75, 16]), (restricted, [20, 75, 75, 15])]:
        assert np.all(masks @ np.eye(4, dtype=int)[cls] == expected)
    print(
        "All 1,000 paired masks match. Every restricted draw has 20, 75, 75 and 15 images in the four categories.",
        flush=True,
    )
    if "--tables" not in sys.argv:
        return
    for col, mask in enumerate([draws, restricted], 1):

        def ap(k):
            data = rr.get(k)
            return np.array([rr.ap(data, w)[2] for w in mask])

        A, D, B, C, decode, wop, v8, v8fp, v10, v10fp = map(
            ap,
            [
                "11fp",
                "11fix",
                "B",
                "C",
                "11decode",
                "11wop",
                "8fix",
                "8fp",
                "10both",
                "10fp",
            ],
        )
        for i, values in enumerate(
            [
                A,
                D,
                decode,
                wop,
                D - A,
                B - A,
                C - A,
                D - B - C + A,
                decode - D,
                decode - wop,
                v8 - v8fp,
                v10 - v10fp,
            ]
        ):
            actual = interval(values)
            assert actual == ref["S12"][i][col], (i, col, actual, ref["S12"][i][col])
        print(
            "S12 column",
            col,
            "all 12 medians and 24 percentile limits verified.",
            flush=True,
        )


if __name__ == "__main__":
    main()
