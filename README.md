# eegnet-bci-iv-2a
# EEGNet for Motor Imagery Classification (BCI Competition IV 2a)

A PyTorch implementation of EEGNet, trained and evaluated on the BCI Competition IV 2a dataset for 4-class EEG motor imagery classification.

## Overview

This project implements [EEGNet](https://arxiv.org/abs/1611.08024), a compact convolutional neural network designed specifically for EEG-based brain-computer interfaces (BCIs). The model is trained to classify which of four motor imagery tasks a subject is mentally performing — imagining left-hand movement, right-hand movement, feet movement, or tongue movement — based solely on their EEG signal, with no actual physical movement involved.

Motor imagery classification is a foundational BCI task: successfully decoding imagined movement from EEG enables control interfaces for people with motor impairments, without requiring any muscle activity.

## Dataset

[BCI Competition IV 2a](https://www.bbci.de/competition/iv/#dataset2a) (accessed via [MOABB](https://neurotechx.github.io/moabb/)):
- 9 subjects, 22 EEG channels, 250 Hz original sampling rate
- 4 balanced classes: left hand, right hand, feet, tongue
- Two recording sessions per subject (576 trials total per subject after combining both)

Preprocessing: band-pass filtered to 4-38 Hz (isolating the mu and beta EEG rhythms relevant to motor imagery) and resampled to 128 Hz.

## Model

EEGNet-8,2 (Lawhern et al., 2018) — a compact CNN using depthwise and separable convolutions to learn temporal (frequency) filters followed by spatial filters, mimicking classical EEG analysis techniques like CSP, but learned end-to-end. Chosen specifically for its small parameter count, which suits the limited data available per subject in this dataset.

## Project Structure

```text
.
├── src/
│   ├── dataset.py          # Loads and preprocesses data via MOABB
│   ├── model.py            # EEGNet architecture
│   ├── train.py            # Single-subject training
│   └── evaluate.py         # Loads a checkpoint and reports per-class metrics
│
└── loop/
    └── run_all_subjects.py # Trains and benchmarks across all 9 subjects
```
## Setup

```bash
python -m venv venv
venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

## Usage

Train a single subject:
```bash
python src/train.py
```

Train and benchmark all 9 subjects:
```bash
python src/run_all_subjects.py
```

Evaluate a saved checkpoint with per-class metrics:
```bash
python src/evaluate.py
```

## Results

4-class classification accuracy, evaluated on a held-out 20% validation split per subject:

| Subject | Accuracy |
|---------|----------|
| 1       | 0.8621   |
| 2       | 0.3621   |
| 3       | 0.9483   |
| 4       | 0.6379   |
| 5       | 0.4569   |
| 6       | 0.4914   |
| 7       | 0.8793   |
| 8       | 0.8621   |
| 9       | 0.9052   |

**Mean: 71.2% | Std: 21.3%**

Results are consistent with published EEGNet benchmarks on this dataset (~70-75% average within-subject accuracy). The large standard deviation reflects well-documented inter-subject variability in motor imagery BCI — sometimes called "BCI illiteracy" — rather than a modeling issue; several published follow-up works build on EEGNet specifically to address this consistency problem.
