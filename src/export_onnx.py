import torch
from model import EEGNet

model = EEGNet(n_classes=4, channels=22, samples=513)
model.load_state_dict(torch.load("eegnet_subject1_best.pth", map_location="cpu"))
model.eval()

dummy_input = torch.randn(1, 1, 22, 513)

torch.onnx.export(
    model,
    dummy_input,
    "eegnet_subject1.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=13
)

print("Export complete: eegnet_subject1.onnx created")