import numpy as np
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

def load_subject_data(subject_id):
    dataset = BNCI2014_001()
    paradigm = MotorImagery(n_classes=4, fmin=4, fmax=38, resample=128)

    X, y, metadata = paradigm.get_data(dataset=dataset, subjects=[subject_id])

    label_map = {label: idx for idx, label in enumerate(np.unique(y))}
    y_encoded = np.array([label_map[label] for label in y])

    return X.astype(np.float32), y_encoded, metadata

if __name__ == "__main__":
    X, y, meta = load_subject_data(subject_id=1)
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("classes:", np.unique(y))