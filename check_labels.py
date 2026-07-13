import numpy as np
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

dataset = BNCI2014_001()
paradigm = MotorImagery(n_classes=4, fmin=4, fmax=38, resample=128)

X, y, metadata = paradigm.get_data(dataset=dataset, subjects=[1])

print("Original string labels, in the order np.unique() sorts them:")
for idx, label in enumerate(np.unique(y)):
    print(f"  {idx} -> {label}")