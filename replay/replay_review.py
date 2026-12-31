"""Offline replay of the reported apple APs from score, match and group records.
Run: python -I replay_review.py [--bootstrap] [--kernel] [--sensitivity]
No model weights, imagery, local training paths or network access required.
"""

from pathlib import Path
import json, hashlib, sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from review_input import review_directory

BASE = review_directory()
info = json.loads((BASE / "design.json").read_text("utf8"))
N = 339
with np.load(BASE / "sampling.npz", allow_pickle=False) as z:
    cluster = z["group"]
    weights = z["weights"]
    target = z["target_counts"]
    variants = z["draws"]
    screened = z["screened"]
assert (len(cluster), len(np.unique(cluster)), weights.shape, target.sum()) == (
    339,
    241,
    (2000, 241),
    395,
)
assert np.all(weights.sum(1) == 241)


def get(name):
    with np.load(BASE / "records" / (name + ".npz"), allow_pickle=False) as z:
        return tuple(z[x] for x in ["image", "score", "category", "hit"])


def ap(records, multiplicity=None, mode="default"):
    image, score, category, hit = records
    multiplicity = np.ones(N, dtype=int) if multiplicity is None else multiplicity
    counts = multiplicity @ target
    assert np.all(counts > 0)
    rows = np.repeat(np.arange(len(image)), multiplicity[image])
    order = rows[
        np.argsort(-score[rows], kind="quicksort" if mode == "default" else "stable")
    ]
    matrix = np.zeros((4, 10))
    for c in range(4):
        select = order[category[order] == c]
        if not len(select):
            continue
        num = hit[select].cumsum(axis=0)
        rec = num / counts[c]
        prec = num / np.arange(1, len(num) + 1)[:, None]
        if mode == "blocks":
            last = np.r_[np.diff(score[select]) != 0, True]
            rec, prec = rec[last], prec[last]
        prec = np.maximum.accumulate(prec[::-1], axis=0)[::-1]
        for j in range(10):
            r = np.concatenate(([0.0], rec[:, j], [rec[-1, j], 1.0]))
            p = np.concatenate(([1.0], prec[:, j], [0.0, 0.0]))
            y = np.interp(np.linspace(0, 1, 101), r, p)
            matrix[c, j] = (0.5 * (y[0] + y[-1]) + y[1:-1].sum()) / 100
    return np.array([matrix[:, 0].mean(), matrix[:, 5].mean(), matrix.mean()])


def kernel():
    import onnxruntime as ort
    from onnx import helper as h, numpy_helper as nh, TensorProto as T

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    for row in info["units"]:
        S = np.float32(row["S"] / row["divisor"])
        Z = row["Z"]
        a = [
            nh.from_array(np.array(v, dtype=d), k)
            for k, v, d in [
                ("S", S, "f"),
                ("Z", Z, "int8"),
                ("s", row["s"], "f"),
                ("z", row["z"], "int8"),
            ]
        ]
        node = h.make_node(
            "QLinearConcat",
            ["S", "Z", "box", "S", "Z", "score", "s", "z"],
            ["out"],
            axis=1,
            domain="com.microsoft",
        )
        graph = h.make_graph(
            [node],
            "isolated_merge",
            [h.make_tensor_value_info(n, T.INT8, [1, 256]) for n in ["box", "score"]],
            [h.make_tensor_value_info("out", T.INT8, [1, 512])],
            a,
        )
        model = h.make_model(
            graph,
            opset_imports=[h.make_opsetid("", 17), h.make_opsetid("com.microsoft", 1)],
            ir_version=9,
        )
        session = ort.InferenceSession(
            model.SerializeToString(), opts, providers=["CPUExecutionProvider"]
        )
        q = np.arange(-128, 128, dtype="int8")[None, :]
        out = session.run(None, {"box": q, "score": q})[0]
        assert np.array_equal(out[:, :256], q)
        levels = len(set(out[0, 256:].tolist()) - {Z})
        assert levels == row["possible_positive_levels"], (
            row["model"],
            row["divisor"],
            levels,
        )
    print("Checked 20 CPU kernels over all 256 signed input codes.")


def resample(name, draws, keys):
    dist = {}
    for k in keys:
        records = get(k)
        dist[k] = np.array([ap(records, w) for w in draws])
    contrasts = {
        "B minus 11fp": dist["B"] - dist["11fp"],
        "C minus 11fp": dist["C"] - dist["11fp"],
        "11fix minus 11fp": dist["11fix"] - dist["11fp"],
        "interaction": dist["11fp"] - dist["B"] - dist["C"] + dist["11fix"],
        "11decode minus 11fix": dist["11decode"] - dist["11fix"],
        "11decode minus 11wop": dist["11decode"] - dist["11wop"],
    }
    for k, v in contrasts.items():
        limits = np.percentile(v, [2.5, 97.5], axis=0)
        np.testing.assert_allclose(limits, info["limits"][name][k], rtol=0, atol=1e-10)
        print(
            name,
            k,
            "AP50-95 median and percentile limits",
            np.median(v[:, 2]),
            limits[:, 2],
        )


if __name__ == "__main__":
    for row in info["calibration"]:
        assert row["M"] < row["half"] and row["ptq_nonzero"] == 0
    for k, v in info["expected"].items():
        np.testing.assert_allclose(ap(get(k)), v, rtol=0, atol=1e-10, err_msg=k)
    print(
        "Verified",
        len(info["expected"]),
        "AP triples and",
        len(info["calibration"]),
        "calibration grids.",
    )
    import csv

    for name, expected in [
        ("10ptq", [1712, 0, 0, 0, 0, 0]),
        ("10mid", [1712, 1712, 1601, 1712, 1712, 0]),
    ]:
        with (BASE / (name + "_trace.csv")).open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        assert [int(x["i"]) for x in rows] == list(range(N))
        assert all(x["identical"] == "True" and float(x["max_diff"]) == 0 for x in rows)
        assert [
            sum(int(x[k]) for x in rows)
            for k in [
                "sigmoid_nz",
                "merge1_nz",
                "topk1_nz",
                "topk2_nz",
                "scoreQ_nz",
                "returned",
            ]
        ] == expected
        if name == "10mid":
            assert all(
                x["edited_" + k + "_match"] == "True"
                for k in ["ids", "boxes", "scores"]
                for x in rows
            )
    for k, v in info["ties"].items():
        for mode, expected in v.items():
            np.testing.assert_allclose(
                ap(get(k), mode=mode), expected, rtol=0, atol=1e-10
            )
    print(
        "Checked 678 trace rows and", len(info["ties"]), "sets of score-order checks."
    )
    keys = ["11fp", "11fix", "B", "C", "11decode", "11wop"]
    if "--kernel" in sys.argv:
        kernel()
    if "--bootstrap" in sys.argv:
        resample("bootstrap", weights[:, cluster], keys)
    if "--sensitivity" in sys.argv:
        resample("one", variants, keys)
        resample("screened", screened, keys)
