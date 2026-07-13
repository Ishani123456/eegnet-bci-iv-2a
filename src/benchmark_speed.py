import time
import torch
import numpy as np
import onnxruntime as ort

from model import EEGNet

torch.manual_seed(42)
sample_input = torch.randn(1, 1, 22, 513)
sample_input_np = sample_input.numpy()

n_warmup = 10
n_runs = 500

# ---- PyTorch benchmark ----
pytorch_model = EEGNet(n_classes=4, channels=22, samples=513)
pytorch_model.load_state_dict(torch.load("eegnet_subject1_best.pth", map_location="cpu"))
pytorch_model.eval()

with torch.no_grad():
    for _ in range(n_warmup):
        pytorch_model(sample_input)

    pytorch_times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        pytorch_model(sample_input)
        end = time.perf_counter()
        pytorch_times.append(end - start)

pytorch_mean = np.mean(pytorch_times) * 1000
pytorch_std = np.std(pytorch_times) * 1000

# ---- ONNX Runtime benchmark ----
ort_session = ort.InferenceSession("eegnet_subject1.onnx")

for _ in range(n_warmup):
    ort_session.run(None, {"input": sample_input_np})

onnx_times = []
for _ in range(n_runs):
    start = time.perf_counter()
    ort_session.run(None, {"input": sample_input_np})
    end = time.perf_counter()
    onnx_times.append(end - start)

onnx_mean = np.mean(onnx_times) * 1000
onnx_std = np.std(onnx_times) * 1000

# ---- Results ----
print(f"PyTorch  — mean: {pytorch_mean:.3f} ms, std: {pytorch_std:.3f} ms, min: {min(pytorch_times)*1000:.3f} ms, max: {max(pytorch_times)*1000:.3f} ms")
print(f"ONNX RT  — mean: {onnx_mean:.3f} ms, std: {onnx_std:.3f} ms, min: {min(onnx_times)*1000:.3f} ms, max: {max(onnx_times)*1000:.3f} ms")
print(f"Speedup: {pytorch_mean / onnx_mean:.2f}x")