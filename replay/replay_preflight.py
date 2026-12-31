"""Verify the realized split and separate two FP16 threshold events. No network or inference."""

import csv, json, sys
from collections import Counter
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base))
import replay_review as rr

base = rr.BASE
if not __debug__ or np.__version__ != "1.24.4":
    raise RuntimeError("Use Python 3.8.7, NumPy 1.24.4, with assertions enabled.")
with (base / "audit/split_manifest.csv").open(encoding="utf8") as f:
    rows = [
        {k: (v if k == "split" else int(v)) for k, v in row.items()}
        for row in csv.DictReader(f)
    ]
assert [x["rank"] for x in rows] == list(range(2230))
groups = {}
parts = {}
for x in rows:
    pair = (x["split"], x["class_id"])
    assert groups.setdefault(x["global_group"], pair) == pair
    assert x["unique_boxes"] > 0 and x["split"] in ("train", "val", "test")
assert sorted(groups) == list(range(1602))
for part, n, expected, images in [
    ("train", 1563, [350, 350, 350, 71], [350, 350, 350, 513]),
    ("val", 328, [75, 75, 75, 15], [75, 75, 75, 103]),
    ("test", 339, [75, 75, 75, 16], [75, 75, 75, 114]),
]:
    items = parts[part] = [x for x in rows if x["split"] == part]
    assert [x["image"] for x in items] == list(range(n))
    ids = sorted({x["global_group"] for x in items})
    local = {g: i for i, g in enumerate(ids)}
    assert all(x["group"] == local[x["global_group"]] for x in items)
    assert [sum(groups[g][1] == c for g in ids) for c in range(4)] == expected
    assert [sum(x["class_id"] == c for x in items) for c in range(4)] == images
    print(part, n, "files;", len(ids), "groups;", expected)
for c in range(4):
    sizes = [
        sum(t == (s, c) for t in groups.values()) for s in ("train", "val", "test")
    ]
    assert sizes[:2] == [round(sum(sizes) * p) for p in (0.7, 0.15)]
for x in parts["test"]:
    i = x["image"]
    assert x["group"] == rr.cluster[i]
    assert rr.target[i, x["class_id"]] == x["unique_boxes"] == rr.target[i].sum()
indices = json.loads((base / "training_indices.json").read_text("utf8"))
assert len(indices) == len(rr.info["calibration"]) == 44
for spec in rr.info["calibration"]:
    ids = indices[spec["key"]]
    n = spec["n"]
    assert len(set(ids)) == len(ids) == n and min(ids) >= 0 and max(ids) < 1563
    files = [parts["train"][i] for i in ids]
    assert len({x["global_group"] for x in files}) == spec["nkeys"], spec["key"]
    if spec["method"] == "sorted":
        assert ids == list(range(n))
    if spec["method"] == "balanced":
        assert Counter(x["class_id"] for x in files) == {k: n // 4 for k in range(4)}
print(
    "All 44 calibration samples refer to training files; all test groups and target counts match sampling.npz."
)


def fp(n):
    with np.load(base / ("audit/fp16_%dt.npz" % n), allow_pickle=False) as z:
        return tuple(z[k] for k in ("image", "score", "category", "hit"))


a, b = fp(5), fp(6)
count_image = json.loads((base / "audit/fp16_trace.json").read_text("utf8"))["index"]
(meta_path,) = (base / "audit").glob("fp16_[0-9]*[0-9].json")
meta = json.loads(meta_path.read_text("utf8"))
match_image = meta["index"]
assert count_image != match_image
assert np.flatnonzero(
    np.bincount(a[0], minlength=339) != np.bincount(b[0], minlength=339)
).tolist() == [count_image]
cut = np.flatnonzero(a[0] == count_image)[-1]
assert not a[3][cut].any()
trim = tuple(np.delete(v, cut, axis=0) for v in a)
assert np.array_equal(trim[0], b[0])
loc = np.flatnonzero(b[0] == match_image)
idx = loc[0]
assert len(loc) == 13 and np.argwhere(trim[3] != b[3]).tolist() == [[idx, 7]]
assert trim[2][idx] == b[2][idx] == 1 and not trim[3][idx, 7] and b[3][idx, 7]
assert meta["iou5"] < 0.85 <= meta["iou6"] and meta["targets"] == 1
for v, t in [(trim, 5), (b, 6)]:
    assert v[1][idx] == meta["score%d" % t]
    assert np.array_equal(v[3][idx], np.arange(50, 100, 5) / 100 <= meta["iou%d" % t])
print("Two threshold events: unmatched detection removed; one flag gained at IoU 0.85.")


# A row denotes rank within an image, not necessarily the same underlying candidate across runs.
def replace(ids):
    am = ~np.isin(a[0], ids)
    bm = np.isin(b[0], ids)
    arrays = [np.concatenate([u[am], v[bm]]) for u, v in zip(a, b)]
    order = np.argsort(arrays[0], kind="stable")
    return tuple(x[order] for x in arrays)


reset = tuple(v.copy() for v in b)
reset[3][idx, 7] = False
for mode in ["default", "stable"]:
    f = lambda x: rr.ap(x, mode=mode)
    first, last = f(a), f(b)
    both = f(replace([count_image, match_image]))
    print(
        mode,
        "AP50-95, 5t / 6t / 5t with count event / match event / both from 6t:",
        *[
            format(x[2], ".12f")
            for x in (first, last, f(trim), f(replace([match_image])), both)
        ],
    )
    changes = (last[2] - first[2], last[2] - both[2], last[2] - f(reset)[2])
    print(
        "6t minus 5t, two-image residual, effect of the one TP flag at fixed 6t scores:",
        *(format(x, ".12f") for x in changes),
    )
    if mode == "default":
        np.testing.assert_allclose(
            [first[2], last[2], both[2]],
            [0.6356126737061191, 0.6359643048431608, 0.6359637932923585],
            atol=1e-12,
            rtol=0,
        )
    else:
        np.testing.assert_array_equal(f(trim), first)
print(
    "PASS: archived post-match replay. Raw image membership and IoUs require the private inputs."
)
