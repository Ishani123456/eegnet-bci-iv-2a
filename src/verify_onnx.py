import onnx

model = onnx.load("eegnet_subject1.onnx")
onnx.checker.check_model(model)

print("ONNX model is valid.")
print("Input shape:", model.graph.input[0].type.tensor_type.shape)
print("Output shape:", model.graph.output[0].type.tensor_type.shape)