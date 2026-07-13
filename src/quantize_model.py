import numpy as np
from onnxruntime.quantization import quantize_static, QuantFormat, CalibrationDataReader
from dataset import load_subject_data

class EEGCalibrationReader(CalibrationDataReader):
    def __init__(self, calibration_data):
        self.data = calibration_data
        self.index = 0

    def get_next(self):
        if self.index >= len(self.data):
            return None
        sample = self.data[self.index:self.index+1]
        self.index += 1
        return {"input": sample}

X, y, _ = load_subject_data(subject_id=1)
X = X[:, np.newaxis, :, :].astype(np.float32)

n_calibration_samples = 50
calibration_data = X[:n_calibration_samples]

reader = EEGCalibrationReader(calibration_data)

quantize_static(
    model_input="eegnet_subject1.onnx",
    model_output="eegnet_subject1_int8.onnx",
    calibration_data_reader=reader,
    quant_format=QuantFormat.QDQ
)

print("Quantization complete: eegnet_subject1_int8.onnx created")