"""MobileNetV2 on CIFAR-10: train, export to ONNX, INT8 static quantization, CPU benchmark."""
import argparse, json, os, platform, random, time

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                      QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-size", type=int, default=5000)
    p.add_argument("--test-size", type=int, default=2000)
    p.add_argument("--calib-size", type=int, default=200)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_data(a):
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train = datasets.CIFAR10("data", train=True, download=True, transform=tfm)
    test = datasets.CIFAR10("data", train=False, download=True, transform=tfm)
    rng = np.random.default_rng(a.seed)
    train_idx = rng.choice(len(train), a.train_size, replace=False)
    test_idx = rng.choice(len(test), a.test_size, replace=False)
    calib_idx = rng.choice(train_idx, a.calib_size, replace=False)  # never from test data

    def loader(ds, idx, bs, shuffle=False):
        return DataLoader(Subset(ds, idx.tolist()), batch_size=bs, shuffle=shuffle, num_workers=2)

    return (loader(train, train_idx, a.batch_size, True),
            loader(test, test_idx, a.batch_size),
            loader(train, calib_idx, 1))


def train_model(a, train_loader, device):
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    model.classifier[1] = torch.nn.Linear(model.last_channel, 10)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    for epoch in range(a.epochs):
        total = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        print(f"epoch {epoch + 1}: loss {total / len(train_loader.dataset):.4f}")
    return model.cpu().eval()


class CalibReader(CalibrationDataReader):
    def __init__(self, loader):
        self.batches = iter([{"input": x.numpy()} for x, _ in loader])

    def get_next(self):
        return next(self.batches, None)


def make_session(path, threads):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def predict(session, loader):
    preds, labels = [], []
    for x, y in loader:
        preds.append(session.run(None, {"input": x.numpy()})[0].argmax(1))
        labels.append(y.numpy())
    return np.concatenate(preds), np.concatenate(labels)


def latency(session, sample, warmup=20, runs=200):
    for _ in range(warmup):
        session.run(None, {"input": sample})
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        session.run(None, {"input": sample})
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times)), float(np.percentile(times, 95))


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def write_readme(a, r):
    f, q = r["fp32"], r["int8"]
    acc_diff = q["accuracy"] - f["accuracy"]
    size_ratio = f["size_mb"] / q["size_mb"]
    speedup = f["p50_ms"] / q["p50_ms"]
    acc_text = (f"changed accuracy by {acc_diff:+.2f} percentage points")
    speed_text = (f"was {speedup:.2f}x faster" if speedup >= 1 else f"was {1 / speedup:.2f}x slower")
    text = f"""# Image Classifier Inference Optimization

MobileNetV2 fine-tuned on a CIFAR-10 subset, exported to ONNX and quantized to INT8 with
ONNX Runtime post-training static quantization. Both models are compared on CPU.

## Pipeline
PyTorch training -> ONNX export (FP32) -> graph pre-processing -> calibration -> INT8 (QDQ) -> benchmark

## Results

| Model | Accuracy | Size (MB) | Latency p50 (ms) | Latency p95 (ms) |
|---|---|---|---|---|
| FP32 | {f['accuracy']:.2f}% | {f['size_mb']:.2f} | {f['p50_ms']:.2f} | {f['p95_ms']:.2f} |
| INT8 | {q['accuracy']:.2f}% | {q['size_mb']:.2f} | {q['p50_ms']:.2f} | {q['p95_ms']:.2f} |

INT8 was {size_ratio:.2f}x smaller, {acc_text}, and {speed_text} (median latency).
FP32 and INT8 predicted the same class on {r['agreement']:.2f}% of test images.

## Setup
- Data: {a.train_size} train, {a.test_size} test, {a.calib_size} calibration images (calibration drawn from train only)
- Training: {a.epochs} epochs, AdamW, lr {a.lr}, batch {a.batch_size}, seed {a.seed}
- Quantization: per-channel QInt8 weights, QUInt8 activations, MinMax calibration, reduce_range
- Latency: batch size 1, {a.threads} threads, 20 warm-up + 200 timed runs, inference only
- CPU: {r['cpu']}
- Versions: torch {r['torch']}, onnxruntime {r['onnxruntime']}

## Run
```bash
pip install -r requirements.txt
python optimize.py
```

## Limitations
- Accuracy is measured on a {a.test_size}-image subset, not the full 10,000-image test set.
- Latency depends on the CPU. Shared cloud machines such as Colab are noisy.
- CIFAR-10 images are upscaled from 32x32 to 224x224.

## References
- Sandler et al., MobileNetV2: Inverted Residuals and Linear Bottlenecks (2018)
- Jacob et al., Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference (2018)
- ONNX Runtime quantization documentation: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
- torchvision pretrained MobileNetV2 weights; CIFAR-10 (Krizhevsky, 2009)
- Code written with AI assistance (Claude).
"""
    with open("README.md", "w") as out:
        out.write(text)


def main():
    a = parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("training device:", device)
    os.makedirs("models", exist_ok=True)
    fp32, prep, int8 = "models/fp32.onnx", "models/fp32_prep.onnx", "models/int8.onnx"

    train_loader, test_loader, calib_loader = load_data(a)
    model = train_model(a, train_loader, device)

    torch.onnx.export(model, torch.randn(1, 3, 224, 224), fp32, input_names=["input"],
                      output_names=["logits"], opset_version=17, dynamo=False,
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})

    quant_pre_process(fp32, prep)
    quantize_static(prep, int8, CalibReader(calib_loader), quant_format=QuantFormat.QDQ,
                    per_channel=True, reduce_range=True, activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8, calibrate_method=CalibrationMethod.MinMax)

    results, preds = {}, {}
    sample = next(iter(test_loader))[0][:1].numpy()
    for name, path in [("fp32", fp32), ("int8", int8)]:
        session = make_session(path, a.threads)
        preds[name], labels = predict(session, test_loader)
        p50, p95 = latency(session, sample)
        results[name] = {"accuracy": float((preds[name] == labels).mean() * 100),
                         "size_mb": os.path.getsize(path) / 1e6, "p50_ms": p50, "p95_ms": p95}
        print(name, {k: round(v, 2) for k, v in results[name].items()})

    results.update(agreement=float((preds["fp32"] == preds["int8"]).mean() * 100),
                   cpu=cpu_name(), torch=torch.__version__, onnxruntime=ort.__version__)
    with open("results.json", "w") as out:
        json.dump(results, out, indent=2)
    write_readme(a, results)
    print("Wrote results.json and README.md")


if __name__ == "__main__":
    main()
