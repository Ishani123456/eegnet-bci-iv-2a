import numpy as np
import onnxruntime as ort
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from dataset import load_subject_data

def evaluate_quantized(subject_id=1, onnx_path="eegnet_subject1_int8.onnx"):
    X, y, _ = load_subject_data(subject_id)
    X = X[:, np.newaxis, :, :].astype(np.float32)

    _, X_val, _, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    session = ort.InferenceSession(onnx_path)

    preds = []
    for i in range(len(X_val)):
        sample = X_val[i:i+1]
        output = session.run(None, {"input": sample})[0]
        pred = np.argmax(output, axis=1)[0]
        preds.append(pred)
    preds = np.array(preds)

    print(classification_report(y_val, preds))
    print("Confusion matrix:\n", confusion_matrix(y_val, preds))

if __name__ == "__main__":
    evaluate_quantized(subject_id=1)