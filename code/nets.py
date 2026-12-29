# -*- coding: utf-8 -*-
"""模型定义：物理先验阶次注意力多尺度网络(PO-MSDNet) 及对比基线"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from cfg_sim import PRIOR_ORDERS, PRIOR_SIGMA, N_ORDER, ORDER_MAX

N_CLASS = 10


class SE(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.fc1 = nn.Linear(c, max(4, c // r))
        self.fc2 = nn.Linear(max(4, c // r), c)

    def forward(self, x):            # x: (B,C,L)
        s = x.mean(-1)
        s = torch.sigmoid(self.fc2(F.gelu(self.fc1(s))))
        return x * s.unsqueeze(-1)


class MSDC(nn.Module):
    """多尺度深度可分离膨胀卷积块"""

    def __init__(self, cin, cout, stride=1, multiscale=True):
        super().__init__()
        self.multiscale = multiscale
        dils = (1, 2, 4) if multiscale else (1,)
        self.dw = nn.ModuleList([
            nn.Conv1d(cin, cin, 5, stride=stride, padding=2 * d, dilation=d, groups=cin, bias=False)
            for d in dils])
        self.pw = nn.Conv1d(cin * len(dils), cout, 1, bias=False)
        self.bn = nn.BatchNorm1d(cout)
        self.se = SE(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv1d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm1d(cout))

    def forward(self, x):
        h = torch.cat([c(x) for c in self.dw], 1)
        h = self.bn(self.pw(h))
        h = self.se(F.gelu(h))
        s = x if self.short is None else self.short(x)
        return F.gelu(h + s)


class TimeBranch(nn.Module):
    def __init__(self, width=24, multiscale=True):
        super().__init__()
        c1, c2, c3 = width, width * 2, width * 3
        self.b = nn.Sequential(
            MSDC(1, c1, 1, multiscale), MSDC(c1, c1, 2, multiscale),
            MSDC(c1, c2, 1, multiscale), MSDC(c2, c2, 2, multiscale),
            MSDC(c2, c3, 1, multiscale), MSDC(c3, c3, 2, multiscale))
        self.out_dim = c3

    def forward(self, x):            # (B,L) 或 (B,1,L)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return self.b(x).mean(-1)


def prior_bias(n=N_ORDER, order_max=ORDER_MAX, sigma=PRIOR_SIGMA):
    o = np.linspace(0, order_max, n)
    b = np.zeros(n, np.float32)
    for o0, w in PRIOR_ORDERS:
        b += w * np.exp(-(o - o0) ** 2 / (2 * sigma ** 2))
    return torch.tensor(b).view(1, 1, n)


class OrderBranch(nn.Module):
    """包络阶次谱分支 + 物理先验注意力"""

    def __init__(self, cout=64, prior=True):
        super().__init__()
        self.use_prior = prior
        self.c1 = nn.Conv1d(1, 16, 5, padding=2)
        self.c2 = nn.Conv1d(16, 32, 5, padding=2, stride=2)
        self.c3 = nn.Conv1d(32, cout, 3, padding=1, stride=2)
        self.bn1, self.bn2, self.bn3 = nn.BatchNorm1d(16), nn.BatchNorm1d(32), nn.BatchNorm1d(cout)
        self.score = nn.Conv1d(cout, 1, 1)
        self.register_buffer("bias", prior_bias())
        self.out_dim = cout
        self.last_attn = None

    def forward(self, s):            # (B,1,256)
        h = F.gelu(self.bn1(self.c1(s)))
        h = F.gelu(self.bn2(self.c2(h)))
        h = F.gelu(self.bn3(self.c3(h)))      # (B,64,64)
        a = self.score(h)                     # (B,1,64)
        if self.use_prior:
            a = a + F.interpolate(self.bias, size=a.shape[-1], mode="linear", align_corners=False)
        a = torch.softmax(a, -1)
        self.last_attn = a.detach()
        return (h * a).sum(-1), a


class POMSDNet(nn.Module):
    def __init__(self, width=24, order_prior=True, multiscale=True, dropout=0.3, use_order=True,
                 use_time=True, gate=True):
        super().__init__()
        self.tb = TimeBranch(width, multiscale) if use_time else None
        self.use_order = use_order
        self.use_time = use_time
        self.use_gate = gate
        self.ob = OrderBranch(64, order_prior) if use_order else None
        d = (self.tb.out_dim if use_time else 0) + (self.ob.out_dim if use_order else 0)
        self.gate = nn.Linear(d, d) if (use_order and use_time and gate) else None
        self.head = nn.Sequential(nn.Linear(d, 96), nn.GELU(), nn.Dropout(dropout), nn.Linear(96, N_CLASS))

    def forward(self, x, s=None, return_feat=False):
        parts = []
        if self.use_time:
            parts.append(self.tb(x))
        attn = None
        if self.use_order:
            ho, attn = self.ob(s)
            parts.append(ho)
        h = torch.cat(parts, -1) if len(parts) > 1 else parts[0]
        if self.gate is not None:
            z = torch.sigmoid(self.gate(h)) * h
        else:
            z = h
        logit = self.head(z)
        if return_feat:
            return logit, z, attn
        return logit


class WDCNN(nn.Module):
    """Zhang et al. 2017 宽首层卷积网络（适配 2048 点输入）"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, 64, stride=8, padding=28), nn.BatchNorm1d(16), nn.ReLU(),
            nn.MaxPool1d(2, 2),
            nn.Conv1d(16, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2, 2),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2, 2),
            nn.Conv1d(64, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2, 2),
            nn.Conv1d(64, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1))
        self.fc = nn.Linear(64, N_CLASS)

    def forward(self, x, s=None, return_feat=False):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        z = self.net(x).squeeze(-1)
        logit = self.fc(z)
        return (logit, z, None) if return_feat else logit


class BasicBlock1D(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.sc = None
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv1d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm1d(cout))

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        s = x if self.sc is None else self.sc(x)
        return F.relu(h + s)


class ResNet1D(nn.Module):
    def __init__(self, w=(24, 48, 96)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, w[0], 15, stride=2, padding=7, bias=False),
                                  nn.BatchNorm1d(w[0]), nn.ReLU())
        blocks = []
        cin = w[0]
        for i, c in enumerate(w):
            stride = 2 if i > 0 else 1
            blocks += [BasicBlock1D(cin, c, stride), BasicBlock1D(c, c, 1)]
            cin = c
        self.body = nn.Sequential(*blocks)
        self.fc = nn.Linear(cin, N_CLASS)

    def forward(self, x, s=None, return_feat=False):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        z = self.body(self.stem(x)).mean(-1)
        logit = self.fc(z)
        return (logit, z, None) if return_feat else logit


class Transformer1D(nn.Module):
    def __init__(self, d=64, layers=2, heads=4, patch=16, stride=8):
        super().__init__()
        self.emb = nn.Conv1d(1, d, patch, stride=stride)
        self.pos = nn.Parameter(torch.zeros(1, 1024, d))
        layer = nn.TransformerEncoderLayer(d, heads, 128, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.fc = nn.Linear(d, N_CLASS)

    def forward(self, x, s=None, return_feat=False):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        h = self.emb(x).transpose(1, 2)
        n = h.shape[1]
        h = h + self.pos[:, :n]
        z = self.enc(h).mean(1)
        logit = self.fc(z)
        return (logit, z, None) if return_feat else logit


def build(name):
    if name == "ours":
        return POMSDNet(gate=False)
    if name == "ours_concat":
        return POMSDNet(gate=False)
    if name == "ord_only":
        return POMSDNet(use_time=False)
    if name == "ours_noent":          # 由 train 端 lam_ent=0 实现
        return POMSDNet()
    if name == "ours_w32":
        return POMSDNet(width=32)
    if name == "abl_noorder":
        return POMSDNet(use_order=False)      # 仅时间分支，彻底不用阶次表示
    if name == "abl_noprior":
        return POMSDNet(order_prior=False)    # 阶次注意力无物理偏置
    if name == "abl_noms":
        return POMSDNet(multiscale=False)
    if name == "abl_nocoral":
        return POMSDNet()                    # 网络同 ours，训练不带 CORAL
    if name == "wdcnn":
        return WDCNN()
    if name == "resnet1d":
        return ResNet1D()
    if name == "transformer1d":
        return Transformer1D()
    raise KeyError(name)


def count_params(m):
    return sum(p.numel() for p in m.parameters())

