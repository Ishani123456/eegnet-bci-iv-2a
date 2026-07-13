import torch
import numpy as np
import onnxruntime as ort

from model import EEGNet

torch.manual_seed(42)
sample_input = torch.randn(1, 1, 22, 513)

pytorch_model = EEGNet(n_classes=4, channels=22, samples=513)
pytorch_model.load_state_dict(torch.load("eegnet_subject1_best.pth", map_location="cpu"))
pytorch_model.eval()

with torch.no_grad():
    pytorch_output = pytorch_model(sample_input).numpy()

ort_session = ort.InferenceSession("eegnet_subject1.onnx")
onnx_output = ort_session.run(None, {"input": sample_input.numpy()})[0]

print("PyTorch output:", pytorch_output)
print("ONNX output:", onnx_output)
print("Max absolute difference:", np.max(np.abs(pytorch_output - onnx_output)))