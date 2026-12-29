# -*- coding: utf-8 -*-
"""生成仿真数据集：训练(A+B) / 验证(A+B) / 测试(C, D 未见工况)"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cfg_sim import (FS, N, CONDITIONS, CLASS_KEYS, sim_signal,
                     order_spectrum, OUT)

SNR_TRAIN = (-4.0, 16.0)
SNR_TEST = (-6.0, 16.0)


def build(cond_keys, n_per_class, snr_range, seed, load_random=False):
    rng = np.random.default_rng(seed)
    X, So, Y, C, RPM, SNR = [], [], [], [], [], []
    for ci, c in enumerate(cond_keys):
        rpm, load0 = CONDITIONS[c]
        for li, key in enumerate(CLASS_KEYS):
            for _ in range(n_per_class):
                snr = rng.uniform(*snr_range)
                load = rng.uniform(0.0, 3.0) if load_random else load0
                x = sim_signal(key, rpm, load, snr, rng)
                s, _ = order_spectrum(x, rpm)
                X.append(x); So.append(s); Y.append(li); C.append(ci)
                RPM.append(rpm); SNR.append(snr)
    return (np.stack(X).astype(np.float32), np.stack(So).astype(np.float32),
            np.array(Y, np.int64), np.array(C, np.int64),
            np.array(RPM, np.float32), np.array(SNR, np.float32))


if __name__ == "__main__":
    t0 = time.time()
    splits = {
        "train": (["A", "B"], 300, SNR_TRAIN, 1),
        "val": (["A", "B"], 100, SNR_TRAIN, 2),
    }
    for name, (conds, n, sr, sd) in splits.items():
        X, S, Y, C, R, SN = build(conds, n, sr, sd, load_random=True)
        np.savez_compressed(os.path.join(OUT, f"{name}.npz"), x=X, s=S, y=Y, c=C, rpm=R, snr=SN)
        print(name, X.shape, S.shape, "%.1fs" % (time.time() - t0), flush=True)
    for name, cond in [("test_C", "C"), ("test_D", "D")]:
        X, S, Y, C, R, SN = build([cond], 300, SNR_TEST, 11 if cond == "C" else 12)
        np.savez_compressed(os.path.join(OUT, f"{name}.npz"), x=X, s=S, y=Y, c=C, rpm=R, snr=SN)
        print(name, X.shape, "%.1fs" % (time.time() - t0), flush=True)
