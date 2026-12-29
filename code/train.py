# -*- coding: utf-8 -*-
"""训练脚本：CE + CORAL 域对齐 + 注意力熵正则"""
import os, sys, json, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cfg_sim import OUT
from nets import build, count_params

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load(split):
    d = np.load(os.path.join(OUT, f"{split}.npz"))
    return {k: d[k] for k in d.files}


def norm_x(x):
    x = x - x.mean(1, keepdims=True)
    return x / (x.std(1, keepdims=True) + 1e-8)


def augment(x, s, rng, snr_range=(0.0, 15.0)):
    x = x.clone()
    B, L = x.shape
    shift = torch.randint(0, L, (1,)).item()
    x = torch.roll(x, shift, dims=1)
    gain = 0.8 + 0.4 * torch.rand(B, 1)
    x = x * gain
    snr = torch.empty(B, 1).uniform_(*snr_range)
    pn = torch.pow(10.0, -snr / 20.0)
    x = x + pn * torch.randn_like(x)
    return norm_x(x), s


def coral(z, d):
    """z:(B,D) 特征, d:(B,) 工况标签，返回两域协方差对齐损失"""
    zs, zt = z[d == d.min()], z[d == d.max()]
    if len(zs) < 4 or len(zt) < 4:
        return torch.zeros((), device=z.device)
    ds, dt = zs.shape[1], zt.shape[1]
    cs = torch.cov(zs.T + 1e-6)
    ct = torch.cov(zt.T + 1e-6)
    return ((cs - ct) ** 2).sum() / (4 * ds * ds)


def evaluate(model, x, s, y, bs=512):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            xb = torch.tensor(norm_x(x[i:i + bs])).to(DEV)
            sb = torch.tensor(s[i:i + bs]).unsqueeze(1).to(DEV)
            preds.append(model(xb, sb).argmax(1).cpu().numpy())
    return float((np.concatenate(preds) == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ours")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lam_coral", type=float, default=1.0)
    ap.add_argument("--lam_ent", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    name = a.model + (("_" + a.tag) if a.tag else "")
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    tr, va = load("train"), load("val")
    Xtr, Str, Ytr, Ctr = tr["x"], tr["s"], tr["y"], tr["c"]
    Xva, Sva, Yva = va["x"], va["s"], va["y"]

    model = build(a.model).to(DEV)
    npar = count_params(model)
    print(f"[{name}] params={npar/1e6:.3f}M device={DEV}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = int(np.ceil(len(Xtr) / a.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * steps, pct_start=0.15)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    use_order = getattr(model, "use_order", True)
    use_coral = a.lam_coral > 0 and a.model != "abl_nocoral"
    use_ent = a.lam_ent > 0 and getattr(model, "ob", None) is not None
    rng = np.random.default_rng(a.seed)

    hist = {"loss": [], "val_acc": [], "ce": [], "coral": []}
    best, best_state = -1.0, None
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        perm = rng.permutation(len(Xtr))
        tot = cnt = 0
        for i in range(0, len(Xtr), a.bs):
            idx = perm[i:i + a.bs]
            xb = torch.tensor(norm_x(Xtr[idx]))
            sb = torch.tensor(Str[idx]).unsqueeze(1)
            yb = torch.tensor(Ytr[idx])
            db = torch.tensor(Ctr[idx])
            xb, sb = augment(xb, sb, rng)
            xb, sb, yb, db = xb.to(DEV), sb.to(DEV), yb.to(DEV), db.to(DEV)
            logit, z, attn = model(xb, sb, return_feat=True)
            ce = crit(logit, yb)
            loss = ce
            lc = torch.zeros((), device=DEV)
            if use_coral and z is not None and len(torch.unique(db)) > 1:
                lc = coral(z, db)
                loss = loss + a.lam_coral * lc
            if use_ent and attn is not None:
                ent = -(attn * torch.log(attn + 1e-8)).sum(-1).mean()
                loss = loss + a.lam_ent * ent
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            tot += float(loss) * len(idx); cnt += len(idx)
        vacc = evaluate(model, Xva, Sva, Yva)
        hist["loss"].append(tot / cnt); hist["val_acc"].append(vacc)
        hist["ce"].append(float(ce)); hist["coral"].append(float(lc))
        if vacc > best:
            best = vacc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (ep + 1) % 5 == 0 or ep == a.epochs - 1:
            print(f"  ep{ep+1:02d} loss={tot/cnt:.4f} ce={float(ce):.4f} coral={float(lc):.4f} val={vacc:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    os.makedirs(os.path.join(OUT, "runs", name), exist_ok=True)
    torch.save({"state": best_state, "model": a.model, "params": npar, "val_acc": best}, 
               os.path.join(OUT, "runs", name, "best.pt"))
    json.dump({"name": name, "model": a.model, "params": npar, "val_acc": best,
               "epochs": a.epochs, "bs": a.bs, "lr": a.lr, "lam_coral": a.lam_coral,
               "lam_ent": a.lam_ent, "seed": a.seed, "hist": hist, "train_time_s": time.time() - t0},
              open(os.path.join(OUT, "runs", name, "log.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[{name}] best val acc={best:.4f} saved", flush=True)


if __name__ == "__main__":
    main()
