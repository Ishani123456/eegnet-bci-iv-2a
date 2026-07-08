import numpy as np
from train import train_subject

def run_all_subjects(n_subjects=9, epochs=100):
    results = {}

    for subject_id in range(1, n_subjects + 1):
        print(f"Training subject {subject_id}...")
        acc = train_subject(subject_id=subject_id, epochs=epochs, verbose=False)
        results[subject_id] = acc
        print(f"  -> Subject {subject_id} best val accuracy: {acc:.4f}")

    accuracies = list(results.values())
    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)

    print("\n=== Summary across all subjects ===")
    for subject_id, acc in results.items():
        print(f"Subject {subject_id}: {acc:.4f}")
    print(f"\nMean accuracy: {mean_acc:.4f}")
    print(f"Std deviation: {std_acc:.4f}")

    return results

if __name__ == "__main__":
    run_all_subjects(n_subjects=9, epochs=100)