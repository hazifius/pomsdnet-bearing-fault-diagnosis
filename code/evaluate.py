# -*- coding: utf-8 -*-
"""评测：测试工况 C/D 精度、宏F1、混淆矩阵、ECE、拒识曲线、特征导出"""
import os, sys, json, argparse
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cfg_sim import OUT, CLASSES
from nets import build
from train import load, norm_x

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def predict_probs(model, x, s, T=1, bs=512):
    """T>1 时启用 MC-Dropout 多次采样"""
    def enable_dropout(m):
        for mod in m.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.train()
    outs = []
    for _ in range(T):
        outs.append(predict_once(model, x, s, mc=(T > 1)))
    return np.mean(outs, 0)


def predict_once(model, x, s, mc=False):
    if mc:
        model.eval()
        for mod in model.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.train()
    else:
        model.eval()
    ps = []
    with torch.no_grad():
        for i in range(0, len(x), 512):
            xb = torch.tensor(norm_x(x[i:i + 512])).to(DEV)
            sb = torch.tensor(s[i:i + 512]).unsqueeze(1).to(DEV)
            logit, z, _ = model(xb, sb, return_feat=True) if hasattr(model, "tb") else (model(xb, sb), None, None)
            if isinstance(logit, tuple):
                logit = logit[0]
            ps.append(torch.softmax(logit, -1).cpu().numpy())
    return np.concatenate(ps)


def macro_f1(y, p, n=10):
    f1s = []
    for c in range(n):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(f1s))


def confusion(y, p, n=10):
    M = np.zeros((n, n), np.int64)
    for t, q in zip(y, p):
        M[t, q] += 1
    return M


def ece(prob, y, bins=10):
    conf, pred = prob.max(1), prob.argmax(1)
    acc = (pred == y).astype(np.float64)
    e, tot = 0.0, len(y)
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        m = (conf > lo) & (conf <= hi)
        if m.sum() > 0:
            e += m.sum() / tot * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def reject_curve(prob, y):
    conf, pred = prob.max(1), prob.argmax(1)
    order = np.argsort(-conf)
    acc_sorted = (pred[order] == y[order]).astype(np.float64)
    cum = np.cumsum(acc_sorted) / np.arange(1, len(y) + 1)
    cov = np.arange(1, len(y) + 1) / len(y)
    ok = np.where(cum >= 0.95)[0]
    cov95 = float(cov[ok.max()]) if len(ok) else 0.0
    return cov.tolist(), cum.tolist(), cov95, float(conf.mean())


def phys_features(x, s):
    """手工物理特征：包络阶次谱在特征阶次处的显著度 + 时域峭度/峰值因子"""
    from cfg_sim import ORDER_BPFO, ORDER_BPFI, ORDER_BSF, ORDER_FTF, ORDER_MAX, N_ORDER
    orders = np.linspace(0, ORDER_MAX, N_ORDER)
    o_list = [ORDER_FTF, 1.0, ORDER_BSF, 2 * ORDER_BSF, ORDER_BPFO, 2 * ORDER_BPFO, ORDER_BPFI, 2 * ORDER_BPFI]
    F = []
    for xi, si in zip(x, s):
        S = np.expm1(si)
        floor = np.median(S[orders > 0.25]) + 1e-6
        f = []
        for o in o_list:
            m = np.abs(orders - o) < 0.12
            f.append(np.log(S[m].max() / floor + 1e-3) if m.sum() else 0.0)
        xi = xi - xi.mean()
        k = float((xi ** 4).mean() / (xi.var() ** 2 + 1e-12))
        cf = float(np.abs(xi).max() / (np.abs(xi).mean() + 1e-12))
        F.append(f + [np.log(k + 1e-6), np.log(cf + 1e-6)])
    return np.array(F, np.float32)


def rule_baseline(x_tr, s_tr, y_tr, x_te, s_te):
    """传统方案：手工物理特征 + 标准化最近类中心分类器"""
    Ftr, Fte = phys_features(x_tr, s_tr), phys_features(x_te, s_te)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    Ztr, Zte = (Ftr - mu) / sd, (Fte - mu) / sd
    cent = np.stack([Ztr[y_tr == c].mean(0) for c in range(10)])
    d = ((Zte[:, None, :] - cent[None]) ** 2).sum(-1)
    return d.argmin(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--mc", type=int, default=20)
    a = ap.parse_args()
    res_path = os.path.join(OUT, "metrics.json")
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    res.setdefault("runs", {})

    data = {sp: load(sp) for sp in ["val", "test_C", "test_D"]}
    for name in a.runs:
        ck = torch.load(os.path.join(OUT, "runs", name, "best.pt"), map_location="cpu", weights_only=False)
        model = build(ck["model"]).to(DEV)
        model.load_state_dict(ck["state"])
        entry = {"model": ck["model"], "params": ck["params"], "val_acc": ck["val_acc"]}
        for sp in ["val", "test_C", "test_D"]:
            d = data[sp]
            prob = predict_probs(model, d["x"], d["s"], T=1)
            pred = prob.argmax(1)
            e = {"acc": float((pred == d["y"]).mean()), "f1": macro_f1(d["y"], pred),
                 "recall": [float((pred[d["y"] == c] == c).mean()) for c in range(10)]}
            if sp == "test_C":
                e["confusion"] = confusion(d["y"], pred).tolist()
                e["ece"] = ece(prob, d["y"])
                cov, cum, cov95, mconf = reject_curve(prob, d["y"])
                e["cov95"] = cov95; e["mean_conf"] = mconf
                e["reject"] = {"cov": cov[::10], "acc": cum[::10]}
                # MC-Dropout 不确定性
                pmc = predict_probs(model, d["x"], d["s"], T=a.mc)
                conf = pmc.max(1)
                ent = -(pmc * np.log(pmc + 1e-8)).sum(1)
                e["mc"] = {"ece": ece(pmc, d["y"]), "mean_conf": float(conf.mean()),
                           "conf_err": float(conf[pmc.argmax(1) != d["y"]].mean()) if (pmc.argmax(1) != d["y"]).sum() else 0.0,
                           "conf_right": float(conf[pmc.argmax(1) == d["y"]].mean()),
                           "ent_err": float(ent[pmc.argmax(1) != d["y"]].mean()) if (pmc.argmax(1) != d["y"]).sum() else 0.0,
                           "ent_right": float(ent[pmc.argmax(1) == d["y"]].mean()),
                           "acc": float((pmc.argmax(1) == d["y"]).mean())}
                c2, cum2, cov95b, _ = reject_curve(pmc, d["y"])
                e["reject_mc"] = {"cov": c2[::10], "acc": cum2[::10], "cov95": cov95b}
                np.savez_compressed(os.path.join(OUT, f"conf_{name}.npz"), conf=conf,
                                    ok=(pmc.argmax(1) == d["y"]), ent=ent, prob=pmc)
                # 特征与注意力导出（用于可视化）
                if hasattr(model, "tb"):
                    model.eval()
                    feats, attn = [], []
                    with torch.no_grad():
                        for i in range(0, len(d["y"]), 512):
                            xb = torch.tensor(norm_x(d["x"][i:i + 512])).to(DEV)
                            sb = torch.tensor(d["s"][i:i + 512]).unsqueeze(1).to(DEV)
                            lg, z, at = model(xb, sb, return_feat=True)
                            feats.append(z.cpu().numpy())
                            if at is not None:
                                attn.append(at.squeeze(1).cpu().numpy())
                    A = np.concatenate(attn) if attn else None
                    yy = d["y"]
                    np.savez_compressed(os.path.join(OUT, f"viz_{name}.npz"),
                                        feat=np.concatenate(feats), y=yy[:np.concatenate(feats).shape[0]],
                                        attn=A if A is not None else np.zeros((1, 1)))
                    if A is not None:
                        e["attn_by_class"] = [A[yy[:len(A)] == c].mean(0).tolist()
                                              if (yy[:len(A)] == c).sum() else [] for c in range(10)]
            entry[sp] = e
        # 物理规则基线（仅测试集）
        if "rule" not in res:
            rule = {}
            tr_d = data["train"] if "train" in data else load("train")
            for sp in ["test_C", "test_D"]:
                pr = rule_baseline(tr_d["x"], tr_d["s"], tr_d["y"], data[sp]["x"], data[sp]["s"])
                rule[sp] = {"acc": float((pr == data[sp]["y"]).mean()),
                            "f1": macro_f1(data[sp]["y"], pr),
                            "recall": [float((pr[data[sp]["y"] == c] == c).mean()) for c in range(10)],
                            "confusion": confusion(data[sp]["y"], pr).tolist()}
            res["rule"] = rule
            print("rule  C=%.4f  D=%.4f" % (rule["test_C"]["acc"], rule["test_D"]["acc"]), flush=True)
        res["runs"][name] = entry
        print(f"{name}: val={entry['val']['acc']:.4f} C={entry['test_C']['acc']:.4f}/{entry['test_C']['f1']:.4f} "
              f"D={entry['test_D']['acc']:.4f} ECE={entry['test_C']['ece']:.4f} cov95={entry['test_C']['cov95']:.3f}", flush=True)
    json.dump(res, open(res_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", res_path)


if __name__ == "__main__":
    main()

