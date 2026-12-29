# -*- coding: utf-8 -*-
"""汇总三个随机种子的结果，输出均值±标准差 (summary.json)"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cfg_sim import OUT

FAMILIES = ["ours", "wdcnn", "resnet1d", "transformer1d",
            "abl_noorder", "abl_noprior", "abl_noms", "abl_nocoral"]
SEEDS = [1, 2, 3, 4, 5, 6]


def main():
    M = json.load(open(os.path.join(OUT, "metrics.json"), encoding="utf-8"))
    out = {}
    for fam in FAMILIES:
        rows = []
        for s in SEEDS:
            name = f"{fam}_s{s}"
            if name not in M["runs"]:
                continue
            e = M["runs"][name]
            log = os.path.join(OUT, "runs", name, "log.json")
            tt = json.load(open(log, encoding="utf-8"))["train_time_s"] if os.path.exists(log) else 0
            rows.append({"name": name,
                         "val": e["val"]["acc"], "C": e["test_C"]["acc"], "Cf1": e["test_C"]["f1"],
                         "D": e["test_D"]["acc"], "cov95": e["test_C"]["cov95"],
                         "ece": e["test_C"]["ece"], "ece_mc": e["test_C"].get("mc", {}).get("ece", e["test_C"]["ece"]),
                         "cov95_mc": e["test_C"].get("reject_mc", {}).get("cov95", e["test_C"]["cov95"]),
                         "params": e["params"], "time_s": tt})
        if not rows:
            continue
        agg = {}
        for k in ["val", "C", "Cf1", "D", "cov95", "ece", "ece_mc", "cov95_mc", "time_s"]:
            v = np.array([r[k] for r in rows], float)
            agg[k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
        agg["params"] = rows[0]["params"]
        agg["n_seed"] = len(rows)
        out[fam] = agg
        print("%-14s C=%.2f±%.2f  D=%.2f±%.2f  val=%.2f  params=%.3fM" %
              (fam, agg["C"]["mean"] * 100, agg["C"]["std"] * 100,
               agg["D"]["mean"] * 100, agg["D"]["std"] * 100,
               agg["val"]["mean"] * 100, agg["params"] / 1e6))
    out["rule"] = {"test_C": M["rule"]["test_C"], "test_D": M["rule"]["test_D"]}
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("saved summary.json")


if __name__ == "__main__":
    main()
