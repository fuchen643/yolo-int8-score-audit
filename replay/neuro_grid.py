"""Audit score grids, including the single-positive-level interval. No images required.
Run with Python 3.8.7, NumPy 1.24.4, ONNX 1.17.0 and ONNX Runtime 1.19.2.
"""

import json, csv, pathlib, sys
import numpy as np
import onnxruntime as ort
from onnx import helper as h, numpy_helper as nh, TensorProto as T


def kernel(s, z, S, Z, constant_box):
    init = [
        nh.from_array(np.array(v, dtype=dt), name)
        for name, v, dt in [
            ("s", s, "f"),
            ("z", z, "int8"),
            ("S", S, "f"),
            ("Z", Z, "int8"),
        ]
    ]
    node = h.make_node(
        "QLinearConcat",
        ["S", "Z", "boxes", "S", "Z", "scores", "s", "z"],
        axis=1,
        outputs=["out"],
        domain="com.microsoft",
    )
    graph = h.make_graph(
        [node],
        "code_audit",
        [h.make_tensor_value_info(n, T.INT8, [1, 256]) for n in ["boxes", "scores"]],
        [h.make_tensor_value_info("out", T.INT8, [1, 512])],
        init,
    )
    m = h.make_model(
        graph,
        opset_imports=[h.make_opsetid("", 17), h.make_opsetid("com.microsoft", 1)],
        ir_version=9,
    )
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.inter_op_num_threads = 1
    session = ort.InferenceSession(
        m.SerializeToString(), opt, providers=["CPUExecutionProvider"]
    )
    x = np.arange(-128, 128, dtype="int8")[None, :]
    box = np.full_like(x, Z) if constant_box else x
    y = session.run(None, {"boxes": box, "scores": x})[0]
    np.testing.assert_array_equal(y[:, :256], box)
    return y[0, 256:].astype(int)


def audit(folder):
    info = json.loads((folder / "design.json").read_text("utf8"))
    tests = json.loads((folder / "threshold.json").read_text("utf8"))
    rows = []
    for i, x in enumerate(info["units"] + tests):
        micro = i >= len(info["units"])
        src = info["units"][0] if micro else x
        s = src["s"]
        z = src["z"]
        Z = src["Z"]
        assert z == -128 and Z < 127
        S = 2 * x["half"] if micro else x["S"] / x["divisor"]
        M = (127 - z) * s
        r = 2 * M / S
        assert abs(r - x["ratio"]) < 1e-12 and abs(M - x["M"]) < 1e-12
        y = kernel(s, z, S, Z, micro)
        levels = sorted(set(y) - {Z})
        nonzero = int((y != Z).sum())
        assert min(y) == Z
        if micro:
            np.testing.assert_array_equal(y, x["raw_codes"])
            assert x["nonzero"] == nonzero
        else:
            assert len(levels) == x["possible_positive_levels"] and set(
                x["observed_codes"]
            ) <= set(y)
            assert len(set(x["observed_codes"]) - {Z}) == x["observed_positive_levels"]
        if r < 1:
            region = "erased"
            assert levels == []
        elif 1 < r < 3:
            region = "one"
            assert levels == [Z + 1]
        else:
            region = "outside strict intervals"
        rows.append(
            dict(
                test="operator" if micro else "unit",
                model=src["model"],
                factor=x["factor"] if micro else x["divisor"],
                ratio=r,
                region=region,
                nonzero_input_codes=nonzero,
                possible_positive_levels=len(levels),
                observed_positive_levels="" if micro else x["observed_positive_levels"],
                AP50="" if micro else x["mAP50"],
                AP50_95="" if micro else x["mAP5095"],
            )
        )
    assert len(rows) == 33
    for k in ["unit", "operator"]:
        print(
            k,
            [
                (reg, sum(a["test"] == k and a["region"] == reg for a in rows))
                for reg in ("erased", "one", "outside strict intervals")
            ],
        )
    assert sum(x["region"] == "one" for x in rows[:20]) == 3
    return rows


if __name__ == "__main__":
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from review_input import review_directory

    here = review_directory()
    rows = audit(here)
    with (here / "grid_check.csv").open(encoding="utf8") as f:
        assert list(csv.DictReader(f)) == [
            {k: str(v) for k, v in x.items()} for x in rows
        ]
    print("All 33 operator grids checked. No inference or model fitting performed.")
