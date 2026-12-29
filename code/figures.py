# -*- coding: utf-8 -*-
"""全部图表生成（600 dpi）；曲线与柱状图取 3 个种子的均值"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cfg_sim import (OUT, ORDER_BPFO, ORDER_BPFI, ORDER_BSF, ORDER_MAX,
                     CLASSES, CLASS_KEYS, sim_signal, order_spectrum, FS)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 9
M = json.load(open(os.path.join(OUT, "metrics.json"), encoding="utf-8"))
S = json.load(open(os.path.join(OUT, "summary.json"), encoding="utf-8"))
RUNS = M["runs"]
NAME_CN = {"ours": "PO-MSDNet（本文）", "wdcnn": "WDCNN", "resnet1d": "ResNet-1D",
           "transformer1d": "Transformer-1D", "abl_noorder": "去阶次表示",
           "abl_noprior": "去物理先验", "abl_noms": "去多尺度", "abl_nocoral": "去CORAL"}


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", p)


def fig1():
    rng = np.random.default_rng(7)
    keys = ["N", "I3", "O3", "B3"]
    fig, axes = plt.subplots(2, 4, figsize=(9.6, 4.0))
    for j, k in enumerate(keys):
        x = sim_signal(k, 1200, 2.0, 6.0, rng)
        s, orders = order_spectrum(x, 1200)
        t = np.arange(len(x)) / FS * 1000
        ax = axes[0, j]
        ax.plot(t, x, lw=0.6, color="C%d" % j)
        ax.set_xlim(0, 80)
        ax.set_title("(%s) %s" % ("abcd"[j], CLASSES[CLASS_KEYS.index(k)]), fontsize=9)
        ax.set_xlabel("时间 / ms", fontsize=8)
        if j == 0:
            ax.set_ylabel("归一化幅值", fontsize=8)
        ax = axes[1, j]
        ax.plot(orders, np.expm1(s) * 100, lw=0.8, color="C%d" % j)
        ax.set_xlim(0, 10)
        ax.set_xlabel("阶次 / order", fontsize=8)
        if j == 0:
            ax.set_ylabel("包络谱幅值 / %", fontsize=8)
        for o, lb, cl in ((ORDER_BPFO, "BPFO", "0.45"), (2 * ORDER_BSF, "2BSF", "0.3"),
                          (ORDER_BPFI, "BPFI", "0.15")):
            ax.axvline(o, ls="--", lw=0.8, color=cl)
            ax.text(o, ax.get_ylim()[1] * 0.95, lb, fontsize=6, rotation=90,
                    va="top", ha="right", color=cl)
    fig.tight_layout()
    save(fig, "fig1_signal.png")


def fig2():
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")

    def box(x, y, w, h, txt, fc="#E8F0FE", ec="#2F5597", fs=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=1.0))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10,
                                     lw=1.0, color="#404040"))

    box(1, 30, 13, 8, "原始振动信号\n4096 点 / 0.341 s", fc="#FFF2CC", ec="#BF9000")
    box(1, 6, 13, 8, "包络阶次谱\n256 点 / 0~12 阶", fc="#FFF2CC", ec="#BF9000")
    y = 30
    box(17.5, y, 17, 8, "MSDC 块×6\n深度可分离膨胀卷积 1/2/4\nBN→GELU→SE→残差相加", fs=7)
    box(51, y, 9, 8, "全局\n平均池化")
    box(18, 6, 14, 8, "卷积编码器\n1→16→32→64")
    box(36, 6, 11, 8, "特征域\n＋物理偏置")
    box(51, 6, 9, 8, "阶次\n注意力")
    box(64, 19, 11, 8, "特征拼接\n[z$_t$; z$_o$]")
    box(79, 19, 11, 8, "分类头\n136→96→10")
    box(92, 19, 7, 8, "故障\n类别", fc="#E2EFDA", ec="#548235")

    arrow(14, 34, 17.5, 34); arrow(34.5, 34, 51, 34); arrow(60, 34, 66, 26)
    arrow(14, 10, 18, 10); arrow(32, 10, 36, 10); arrow(47, 10, 51, 10); arrow(60, 10, 66, 21)
    arrow(75, 23, 79, 23); arrow(90, 23, 92, 23)

    ax.text(36, 17.5, "物理先验：特征阶次高斯偏置\n（BPFO/BPFI/BSF/2BSF/FTF）", fontsize=7,
            ha="center", color="#C00000")
    ax.annotate("", xy=(41.5, 14.6), xytext=(41.5, 17.0),
                arrowprops=dict(arrowstyle="-|>", color="#C00000", lw=0.8))
    ax.text(82, 12, "L = L$_{CE}$ + λ$_1$L$_{CORAL}$ + λ$_2$L$_{ent}$", fontsize=8.5, ha="center")
    ax.text(50, 2.5, "注：训练阶段在 A(900 r/min)、B(1200 r/min) 两工况上联合优化；"
                     "C(1500 r/min)、D(600 r/min) 仅用于测试", fontsize=7.2, ha="center", color="#595959")
    save(fig, "fig2_arch.png")


def curve(name):
    """3 个种子的验证曲线取均值"""
    accs = []
    for s in (1, 2, 3):
        p = os.path.join(OUT, "runs", f"{name}_s{s}", "log.json")
        if os.path.exists(p):
            accs.append(json.load(open(p, encoding="utf-8"))["hist"]["val_acc"])
    if not accs:
        return None
    L = min(len(a) for a in accs)
    return np.mean([a[:L] for a in accs], 0)


def fig3():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
    ax = axes[0]
    for n, c in (("ours", "C3"), ("wdcnn", "C0"), ("resnet1d", "C1"), ("transformer1d", "C2")):
        y = curve(n)
        if y is None:
            continue
        ax.plot(np.arange(1, len(y) + 1), y, lw=1.2, color=c, label=NAME_CN[n])
    ax.set_xlabel("训练轮次 epoch"); ax.set_ylabel("验证集准确率")
    ax.grid(alpha=0.3, lw=0.5); ax.legend(fontsize=7, loc="lower right")
    ax.set_title("(a) 收敛曲线（工况 A+B，三种子均值）", fontsize=9)

    ax = axes[1]
    key = "ours_s1" if "ours_s1" in RUNS else "ours"
    C = np.array(RUNS[key]["test_C"]["confusion"], float)
    Cn = C / C.sum(1, keepdims=True)
    ax.imshow(Cn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(CLASS_KEYS, fontsize=7); ax.set_yticklabels(CLASS_KEYS, fontsize=7)
    ax.set_xlabel("预测类别"); ax.set_ylabel("真实类别")
    for i in range(10):
        for j in range(10):
            if Cn[i, j] > 0.02:
                ax.text(j, i, "%.0f" % (Cn[i, j] * 100), ha="center", va="center", fontsize=5.5,
                        color="white" if Cn[i, j] > 0.55 else "black")
    ax.set_title("(b) 工况 C 混淆矩阵 / %", fontsize=9)
    fig.tight_layout()
    save(fig, "fig3_train.png")


def fig4():
    fams = ["ours", "wdcnn", "resnet1d", "transformer1d"]
    keys = [("val", "A+B（同工况）"), ("C", "C (1500 r/min)"), ("D", "D (600 r/min)")]
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    w = 0.8 / len(fams)
    for i, n in enumerate(fams):
        vals = [S[n][k]["mean"] * 100 for k, _ in keys]
        errs = [S[n][k]["std"] * 100 for k, _ in keys]
        xs = np.arange(len(keys)) + (i - (len(fams) - 1) / 2) * w
        ax.bar(xs, vals, w, yerr=errs, capsize=2, label=NAME_CN[n], color="C%d" % i,
               error_kw={"lw": 0.8})
        for x, v in zip(xs, vals):
            ax.text(x, v + 2.2, "%.1f" % v, ha="center", fontsize=6.2)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels([l for _, l in keys])
    ax.set_ylabel("准确率 / %"); ax.set_ylim(0, 118)
    ax.grid(axis="y", alpha=0.3, lw=0.5)
    h, l = ax.get_legend_handles_labels()
    rv = [np.nan, M["rule"]["test_C"]["acc"] * 100, M["rule"]["test_D"]["acc"] * 100]
    hb, = ax.plot(range(len(keys)), rv, "k^--", ms=5, lw=0.9)
    h.append(hb); l.append("手工特征+最近类中心")
    ax.legend(h, l, fontsize=6.8, ncol=5, loc="upper center")
    fig.tight_layout()
    save(fig, "fig4_cross.png")


def fig5():
    key = "ours_s1" if "ours_s1" in RUNS else "ours"
    e = RUNS[key]["test_C"]
    if "attn_by_class" not in e:
        return
    A = e["attn_by_class"]
    A2 = RUNS.get("abl_noprior_s1", RUNS.get("abl_noprior", {})).get("test_C", {}).get("attn_by_class")

    def amap(arr, i, n=64):
        v = np.asarray(arr[i], dtype=float).ravel()
        if v.size == 0:
            return np.zeros(n)
        if v.size == n:
            return v
        return np.interp(np.linspace(0, v.size - 1, n), np.arange(v.size), v)

    centers = (np.arange(64) + 0.5) / 64 * ORDER_MAX
    from cfg_sim import PRIOR_ORDERS, PRIOR_SIGMA
    o = np.linspace(0, ORDER_MAX, 256)
    prior = np.zeros_like(o)
    for o0, w in PRIOR_ORDERS:
        prior += w * np.exp(-(o - o0) ** 2 / (2 * PRIOR_SIGMA ** 2))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2), sharey=True)
    fam = {"外圈故障": [4, 5, 6], "内圈故障": [1, 2, 3], "滚动体故障": [7, 8, 9]}
    ax = axes[0]
    ax.fill_between(o, prior / prior.max() * 100, color="0.86", label="物理先验偏置")
    for (k, idx), c in zip(fam.items(), ["C0", "C1", "C4"]):
        m = np.mean([amap(A, i) for i in idx], 0)
        ax.plot(centers, (m / m.max() * 100 if m.max() > 0 else m), lw=1.3, color=c, label="%s平均注意力" % k)
    ax.set_xlabel("阶次 / order"); ax.set_ylabel("归一化响应 / %")
    ax.set_xlim(0, 8); ax.grid(alpha=0.3, lw=0.5); ax.legend(fontsize=6.5)
    ax.set_title("(a) 本文模型（含物理先验）", fontsize=9)

    ax = axes[1]
    ax.fill_between(o, prior / prior.max() * 100, color="0.86", label="物理先验偏置")
    if A2:
        for (k, idx), c in zip(fam.items(), ["C0", "C1", "C4"]):
            m = np.mean([amap(A2, i) for i in idx], 0)
            ax.plot(centers, (m / m.max() * 100 if m.max() > 0 else m), lw=1.3, color=c, ls="--", label="%s（无先验）" % k)
        ax.legend(fontsize=6.5)
    ax.set_xlabel("阶次 / order"); ax.set_xlim(0, 8); ax.grid(alpha=0.3, lw=0.5)
    ax.set_title("(b) 去掉物理先验的对照模型", fontsize=9)
    fig.tight_layout()
    save(fig, "fig5_attn.png")


def tsne(F, perplexity=30.0, n_iter=400, seed=0):
    rng = np.random.default_rng(seed)
    n = F.shape[0]
    F = F - F.mean(0)
    D = ((F[:, None, :] - F[None]) ** 2).sum(-1)
    P = np.zeros((n, n))
    beta = np.ones(n)
    target = np.log(perplexity)
    for i in range(n):
        Di = D[i].copy(); Di[i] = 1e12
        for _ in range(60):
            Pi = np.exp(-Di * beta[i]); Pi[i] = 0
            sP = Pi.sum() + 1e-12
            H = np.log(sP) + beta[i] * (Di * Pi).sum() / sP
            if abs(H - target) < 1e-4:
                break
            beta[i] *= 1.0 + 0.5 * np.sign(H - target) * (1 if abs(H - target) > 0.1 else 0.5)
        P[i] = Pi / sP
    P = (P + P.T) / (2 * n)
    Y = rng.normal(0, 1e-2, (n, 2))
    vel = np.zeros_like(Y)
    for it in range(n_iter):
        ex = 1.0 + ((Y[:, None, :] - Y[None]) ** 2).sum(-1)
        Q = 1.0 / ex; np.fill_diagonal(Q, 0)
        Q = Q / Q.sum()
        PQ = (P * (12 if it < 100 else 1) - Q) * Q
        grad = 4 * ((PQ.sum(1)[:, None] * Y) - PQ @ Y)
        vel = 0.8 * vel - 200.0 * grad
        Y = Y + vel
        Y = Y - Y.mean(0)
    return Y


def fig6():
    key = "ours_s1" if "ours_s1" in RUNS else "ours"
    e = RUNS[key]["test_C"]
    fig = plt.figure(figsize=(9.6, 3.1))
    ax = fig.add_subplot(1, 3, 1)
    cf_path = os.path.join(OUT, f"conf_{key}.npz")
    if os.path.exists(cf_path):
        d = np.load(cf_path)
        cf, ok = d["conf"], d["ok"]
        ax.hist(cf[ok], bins=20, alpha=0.8, label="预测正确", color="C0", range=(0, 1))
        ax.hist(cf[~ok], bins=20, alpha=0.8, label="预测错误", color="C3", range=(0, 1))
    ax.set_xlabel("MC-Dropout 平均置信度"); ax.set_ylabel("样本数")
    ax.legend(fontsize=6.5); ax.grid(alpha=0.3, lw=0.5)
    ax.set_title("(a) 置信度分布（工况 C）", fontsize=9)

    ax2 = fig.add_subplot(1, 3, 2)
    cov = np.array(e["reject"]["cov"]) / 100.0
    acc = np.array(e["reject"]["acc"]) * 100
    ax2.plot(cov * 100, acc, lw=1.3, color="C0", label="单次推理")
    if "reject_mc" in e:
        cov2 = np.array(e["reject_mc"]["cov"]) / 100.0
        acc2 = np.array(e["reject_mc"]["acc"]) * 100
        ax2.plot(cov2 * 100, acc2, lw=1.3, color="C3", ls="--", label="MC-Dropout (T=20)")
    ax2.axhline(95, ls=":", color="0.5", lw=0.8)
    ax2.set_xlabel("覆盖率 / %"); ax2.set_ylabel("拒识后准确率 / %")
    ax2.grid(alpha=0.3, lw=0.5); ax2.legend(fontsize=6.5, loc="lower left")
    ax2.set_title("(b) 覆盖率—准确率曲线", fontsize=9)

    ax3 = fig.add_subplot(1, 3, 3)
    vz = os.path.join(OUT, f"viz_{key}.npz")
    if os.path.exists(vz):
        viz = np.load(vz)
        y_all = viz["y"]
        rng = np.random.default_rng(0)
        idx = np.concatenate([rng.choice(np.where(y_all == c)[0], 80, replace=False)
                              for c in range(10)])
        Y = tsne(viz["feat"][idx].astype(np.float64), n_iter=350)
        yy = y_all[idx]
        for c in range(10):
            m = yy == c
            ax3.scatter(Y[m, 0], Y[m, 1], s=3, alpha=0.85, color=plt.cm.tab10(c), label=CLASSES[c])
        ax3.legend(fontsize=4.5, markerscale=2.2, ncol=2, loc="best", frameon=False)
    ax3.set_xticks([]); ax3.set_yticks([])
    ax3.set_title("(c) 融合特征 t-SNE（工况 C）", fontsize=9)
    fig.tight_layout()
    save(fig, "fig6_uncertainty.png")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6()


