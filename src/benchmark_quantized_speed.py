import time
import numpy as np
import onnxruntime as ort

sample_input = np.random.randn(1, 1, 22, 513).astype(np.float32)

n_warmup = 10
n_runs = 500

session = ort.InferenceSession("eegnet_subject1_int8.onnx")

for _ in range(n_warmup):
    session.run(None, {"input": sample_input})

times = []
for _ in range(n_runs):
    start = time.perf_counter()
    session.run(None, {"input": sample_input})
    end = time.perf_counter()
    times.append(end - start)

times_ms = np.array(times) * 1000

print(f"INT8 ONNX — mean: {times_ms.mean():.3f} ms, std: {times_ms.std():.3f} ms, min: {times_ms.min():.3f} ms, max: {times_ms.max():.3f} ms")