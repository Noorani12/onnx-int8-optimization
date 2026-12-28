# Image Classifier Inference Optimization

MobileNetV2 fine-tuned on a CIFAR-10 subset, exported to ONNX and quantized to INT8 with
ONNX Runtime post-training static quantization. Both models are compared on CPU.

## Pipeline
PyTorch training -> ONNX export (FP32) -> graph pre-processing -> calibration -> INT8 (QDQ) -> benchmark

## Results

| Model | Accuracy | Size (MB) | Latency p50 (ms) | Latency p95 (ms) |
|---|---|---|---|---|
| FP32 | 86.85% | 8.92 | 9.73 | 11.19 |
| INT8 | 78.60% | 2.61 | 7.70 | 8.28 |

INT8 was 3.41x smaller, changed accuracy by -8.25 percentage points, and was 1.26x faster (median latency).
FP32 and INT8 predicted the same class on 82.35% of test images.

## Setup
- Data: 5000 train, 2000 test, 200 calibration images (calibration drawn from train only)
- Training: 2 epochs, AdamW, lr 0.0001, batch 64, seed 42
- Quantization: per-channel QInt8 weights, QUInt8 activations, MinMax calibration, reduce_range
- Latency: batch size 1, 2 threads, 20 warm-up + 200 timed runs, inference only
- CPU: Intel(R) Xeon(R) CPU @ 2.00GHz
- Versions: torch 2.14.1+cu130, onnxruntime 1.32.0

## Run
```bash
pip install -r requirements.txt
python optimize.py
```

## Limitations
- Accuracy is measured on a 2000-image subset, not the full 10,000-image test set.
- Latency depends on the CPU. Shared cloud machines such as Colab are noisy.
- CIFAR-10 images are upscaled from 32x32 to 224x224.

## References
- Sandler et al., MobileNetV2: Inverted Residuals and Linear Bottlenecks (2018)
- Jacob et al., Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference (2018)
- ONNX Runtime quantization documentation: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
- torchvision pretrained MobileNetV2 weights; CIFAR-10 (Krizhevsky, 2009)
- Code written with AI assistance (Claude).
