# -*- coding: utf-8 -*-
"""补算 test_C 全量 3000 样本的阶次注意力与融合特征（确定性前向）。
只更新 metrics.json 中 runs.<name>.test_C.attn_by_class 与 viz_<name>.npz，不动任何指标字段。"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from cfg_sim import OUT
from nets import build
from train import load, norm_x

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def run(name):
    ck = torch.load(os.path.join(OUT, "runs", name, "best.pt"), map_location="cpu", weights_only=False)
    m = build(ck["model"]).to(DEV)
    m.load_state_dict(ck["state"])
    m.eval()
    d = load("test_C")
    feats, attn = [], []
    with torch.no_grad():
        for i in range(0, len(d["y"]), 512):
            xb = torch.tensor(norm_x(d["x"][i:i + 512])).to(DEV)
            sb = torch.tensor(d["s"][i:i + 512]).unsqueeze(1).to(DEV)
            _, z, at = m(xb, sb, return_feat=True)
            feats.append(z.cpu().numpy())
            attn.append(at.squeeze(1).cpu().numpy())
    F, A, y = np.concatenate(feats), np.concatenate(attn), d["y"]
    np.savez_compressed(os.path.join(OUT, f"viz_{name}.npz"), feat=F, attn=A, y=y)
    return A, y


if __name__ == "__main__":
    mp = os.path.join(OUT, "metrics.json")
    res = json.load(open(mp, encoding="utf-8"))
    for name in ["ours_s1", "abl_noprior_s1"]:
        A, y = run(name)
        res["runs"][name]["test_C"]["attn_by_class"] = [
            A[y == c].mean(0).tolist() if (y == c).sum() else [] for c in range(10)]
        print(name, "attn", A.shape, "nonempty classes",
              sum((y == c).sum() > 0 for c in range(10)))
    json.dump(res, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("updated", mp)
