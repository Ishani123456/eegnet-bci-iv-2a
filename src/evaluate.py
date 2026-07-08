import torch
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from model import EEGNet
from dataset import load_subject_data

def evaluate_subject(subject_id=1, checkpoint_path=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, y, _ = load_subject_data(subject_id)
    X = X[:, np.newaxis, :, :]

    _, X_val, _, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    n_classes = len(np.unique(y))
    model = EEGNet(n_classes=n_classes, channels=X.shape[2], samples=X.shape[3]).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    X_tensor = torch.tensor(X_val).to(device)
    with torch.no_grad():
        preds = model(X_tensor).argmax(dim=1).cpu().numpy()

    print(classification_report(y_val, preds))
    print("Confusion matrix:\n", confusion_matrix(y_val, preds))

if __name__ == "__main__":
    evaluate_subject(subject_id=1, checkpoint_path="eegnet_subject1_best.pth")