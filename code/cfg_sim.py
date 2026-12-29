# -*- coding: utf-8 -*-
"""滚动轴承振动信号仿真与阶次域特征：物理参数与基础函数"""
import os
import numpy as np

FS = 12000            # 采样率 Hz
N = 4096              # 每样本点数（0.341 s）
ROOT = r"C:\Users\86173\Doubao\chats\2026-12-28\new-chat-1\dl_bearing"
OUT = os.path.join(ROOT, "res")
os.makedirs(OUT, exist_ok=True)

# 6205-2RS 深沟球轴承几何（CWRU 驱动端）
NB = 9                # 滚动体数
D_BALL = 7.94e-3      # 滚动体直径 m
D_PITCH = 39.04e-3    # 节径 m
ALPHA = 0.0           # 接触角

RATIO = D_BALL / D_PITCH
ORDER_BPFO = 0.5 * NB * (1 - RATIO)                    # 3.585
ORDER_BPFI = 0.5 * NB * (1 + RATIO)                    # 5.415
ORDER_BSF = D_PITCH / (2 * D_BALL) * (1 - RATIO ** 2)  # 2.357
ORDER_FTF = 0.5 * (1 - RATIO)                          # 0.398

FAULT_ORDERS = {"BPFO": ORDER_BPFO, "BPFI": ORDER_BPFI, "BSF": ORDER_BSF, "FTF": ORDER_FTF}

CLASSES = ["正常", "内圈1", "内圈2", "内圈3", "外圈1", "外圈2", "外圈3", "滚动体1", "滚动体2", "滚动体3"]
CLASS_KEYS = ["N", "I1", "I2", "I3", "O1", "O2", "O3", "B1", "B2", "B3"]
defect_part = {"N": None, "I": "BPFI", "O": "BPFO", "B": "BSF"}
SEVERITY = {"1": 0.007, "2": 0.014, "3": 0.021}   # inch（CWRU 三档故障直径）

CONDITIONS = {          # 工况: 转速 rpm, 负载 hp
    "A": (900, 1.0),
    "B": (1200, 2.0),
    "C": (1500, 3.0),
    "D": (600, 0.0),
}

FN_RES = 3000.0        # 结构共振频率 Hz
ZETA = 0.05            # 阻尼比
ORDER_MAX = 12.0       # 阶次谱上限
N_ORDER = 256          # 阶次谱点数


def fr_of(rpm):
    return rpm / 60.0


def impulse_response(fs=FS, fn=FN_RES, zeta=ZETA, length=256):
    t = np.arange(length) / fs
    wd = 2 * np.pi * fn * np.sqrt(1 - zeta ** 2)
    return np.exp(-zeta * 2 * np.pi * fn * t) * np.sin(wd * t)


def _fault_train(dur, f_fault, amp, rng, load_zone=True, jitter=0.01, alt=False, n_sub=1):
    """故障冲击列：每个故障通过周期内产生 n_sub 次子冲击（缺陷尺寸越大冲击越多次）"""
    period = 1.0 / f_fault
    t = np.arange(int(dur * FS)) / FS
    sig = np.zeros_like(t)
    n_imp = int(dur / period) + 2
    phase = rng.random() * period
    for i in range(n_imp):
        ti = phase + i * period * (1 + jitter * rng.standard_normal())
        if ti >= dur:
            continue
        a0 = amp * (0.85 + 0.3 * rng.random())
        if alt and (i % 2 == 1):
            a0 *= 0.55
        if load_zone:
            a0 *= 0.6 + 0.4 * np.cos(2 * np.pi * fr_global[0] * ti)
        for j in range(n_sub):
            tj = ti + j * 0.55e-3 * (1 + 0.05 * rng.standard_normal())
            idx = int(tj * FS)
            if 0 <= idx < len(sig):
                sig[idx] += a0 * (0.55 ** j)
    return sig


fr_global = [15.0]     # 用于载荷区调制的轴频占位
SEV_GAIN = {"1": 0.9, "2": 1.35, "3": 1.9}


def sim_signal(cls_key, rpm, load, snr_db, rng, dur=None):
    """生成一条振动信号"""
    dur = dur or N / FS
    fr = fr_of(rpm)
    fr_global[0] = fr
    t = np.arange(int(dur * FS)) / FS
    # 转速波动（±1%）→ 相位调制
    fluct = 1 + 0.01 * np.sin(2 * np.pi * 0.7 * t + rng.random() * 6.28)
    phase = 2 * np.pi * np.cumsum(fr * fluct) / FS
    # 轴系谐波（不平衡、不对中）
    base = 0.12 * np.sin(phase) + 0.05 * np.sin(2 * phase + 0.4) + 0.02 * np.sin(3 * phase + 1.1)
    base *= (0.8 + 0.2 * rng.random())
    h = impulse_response()
    part = defect_part[cls_key[0]]
    if part is None:
        x = base
    else:
        lv = cls_key[-1]
        amp = SEV_GAIN[lv] * (1.0 + 0.15 * load) * (0.92 + 0.16 * rng.random())
        f_fault = FAULT_ORDERS[part] * fr
        # 滚动体缺陷交替冲击内、外圈 → 包络主峰位于 2×BSF
        double = (part == "BSF")
        pulse = _fault_train(dur, f_fault * (2 if double else 1), amp * (0.6 if double else 1.0),
                             rng, load_zone=(part in ("BPFO", "BSF")), alt=double, n_sub=int(lv))
        impact = np.convolve(pulse, h)[:len(t)] * (1.0 + 0.05 * rng.standard_normal())
        x = base + impact
    x = x / (np.std(x) + 1e-9)
    if snr_db is not None:
        pn = 10 ** (-snr_db / 20.0)
        x = x + pn * rng.standard_normal(len(x))
    return x.astype(np.float32)


def order_spectrum(x, rpm):
    """包络阶次谱：Hilbert 包络 → FFT → 按轴频重采样到阶次轴"""
    n = len(x)
    X = np.fft.fft(x)
    z = np.zeros(n, dtype=complex)
    z[0] = X[0]
    if n % 2 == 0:
        z[1:n // 2] = 2 * X[1:n // 2]
        z[n // 2] = X[n // 2]
    else:
        z[1:(n + 1) // 2] = 2 * X[1:(n + 1) // 2]
    env = np.abs(np.fft.ifft(z))
    env = env - env.mean()
    nfft = 8192
    S = np.abs(np.fft.rfft(env * np.hanning(len(env)), nfft))
    f = np.fft.rfftfreq(nfft, 1 / FS)
    orders = np.linspace(0, ORDER_MAX, N_ORDER)
    S = np.interp(orders * fr_of(rpm), f, S)
    S = S / (S.max() + 1e-9)
    return np.log1p(S).astype(np.float32), orders


# 物理先验：与转速无关的特征阶次及其谐波（用于阶次注意力偏置）
PRIOR_ORDERS = [
    (ORDER_FTF, 0.5),
    (ORDER_BSF, 0.8),
    (2 * ORDER_BSF, 1.0),
    (ORDER_BPFO, 1.0),
    (2 * ORDER_BPFO, 0.7),
    (ORDER_BPFI, 1.0),
    (2 * ORDER_BPFI, 0.7),
    (1.0, 0.4),
]
PRIOR_SIGMA = 0.12   # 高斯偏置带宽（阶次）




