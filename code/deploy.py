# -*- coding: utf-8 -*-
"""部署与性能分析：ONNX 导出、动态/静态 INT8 量化、推理延迟与 RTF、FLOPs"""
import os, sys, json, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cfg_sim import OUT, N, FS
from nets import build, POMSDNet
from train import load, norm_x

DEV = "cuda" if torch.cuda.is_available() else "cpu"
WIN = N / FS


def main():
    name = "ours_s1"
    ck = torch.load(os.path.join(OUT, "runs", name, "best.pt"), map_location="cpu", weights_only=False)
    model = build(ck["model"]).to("cpu").eval()
    model.load_state_dict(ck["state"])
    d = load("val")
    xb = torch.tensor(norm_x(d["x"][:200]))
    sb = torch.tensor(d["s"][:200]).unsqueeze(1)

    # 参数量与 FLOPs
    npar = sum(p.numel() for p in model.parameters())
    from torch.utils.flop_counter import FlopCounterMode
    fc = FlopCounterMode(display=False)
    with fc, torch.no_grad():
        model(xb[:1], sb[:1])
    flops = fc.get_total_flops()

    # 导出 ONNX
    onnx_fp32 = os.path.join(OUT, "pomsdnet_fp32.onnx")
    torch.onnx.export(model, (xb[:1], sb[:1]), onnx_fp32,
                      input_names=["vib", "order"], output_names=["logit"],
                      opset_version=17, dynamo=False)
    import onnx
    from onnxruntime.quantization import quantize_dynamic, quantize_static, QuantType, CalibrationDataReader

    onnx_dyn = os.path.join(OUT, "pomsdnet_int8_dynamic.onnx")
    quantize_dynamic(onnx_fp32, onnx_dyn, weight_type=QuantType.QInt8)

    class Reader(CalibrationDataReader):
        def __init__(self, x, s, n=100):
            self.data = [{"vib": x[i:i + 1].numpy(), "order": s[i:i + 1].numpy()} for i in range(n)]
            self.i = 0

        def get_next(self):
            if self.i >= len(self.data):
                return None
            self.i += 1
            return self.data[self.i - 1]

    onnx_static = os.path.join(OUT, "pomsdnet_int8_static.onnx")
    quantize_static(onnx_fp32, onnx_static, Reader(xb, sb, 100),
                    quant_format=onnxruntime_quant_format(), per_channel=True)

    import onnxruntime as ort

    def bench(path, n=60):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        inp = {"vib": xb[:1].numpy(), "order": sb[:1].numpy()}
        for _ in range(15):
            sess.run(None, inp)
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            sess.run(None, inp)
            ts.append((time.perf_counter() - t0) * 1000)
        ts = np.array(ts)
        return {"latency_ms": float(ts.mean()), "p95_ms": float(np.percentile(ts, 95)),
                "rtf": float(ts.mean() / 1000 / WIN),
                "size_mb": os.path.getsize(path) / 1024 / 1024}

    res = {"params": npar, "flops": int(flops), "window_s": WIN,
           "fp32": bench(onnx_fp32), "int8_dynamic": bench(onnx_dyn), "int8_static": bench(onnx_static)}

    # GPU 单样本延迟（torch, batch=1）
    if DEV == "cuda":
        mg = build(ck["model"]).to(DEV).eval()
        mg.load_state_dict(ck["state"])
        xg, sg = xb[:1].to(DEV), sb[:1].to(DEV)
        for _ in range(20):
            mg(xg, sg)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(100):
            mg(xg, sg)
        torch.cuda.synchronize()
        lat = (time.perf_counter() - t0) / 100 * 1000
        res["gpu_ms"] = lat
        res["gpu_rtf"] = lat / 1000 / WIN

    # 量化一致性：与 FP32 输出的预测一致率
    for tag, path in (("int8_dynamic", onnx_dyn), ("int8_static", onnx_static)):
        so = ort.SessionOptions(); so.intra_op_num_threads = 1
        sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        preds = []
        for i in range(200):
            out = sess.run(None, {"vib": xb[i:i + 1].numpy(), "order": sb[i:i + 1].numpy()})[0]
            preds.append(out.argmax(1))
        preds = np.concatenate(preds)
        with torch.no_grad():
            ref = model(xb[:200], sb[:200]).argmax(1).numpy()
        res[tag]["agree"] = float((preds == ref).mean())

    json.dump(res, open(os.path.join(OUT, "deploy.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items()}, ensure_ascii=False, indent=1))


def onnxruntime_quant_format():
    from onnxruntime.quantization import QuantFormat
    return QuantFormat.QDQ


if __name__ == "__main__":
    main()
