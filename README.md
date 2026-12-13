# Image Deepfake Detection Research Framework

A Python implementation framework for reproducible image-level face deepfake detection experiments.

This repository contains the data-preparation, training, corruption, evaluation, comparison, plotting, and test scripts used by the research pipeline. It does not contain benchmark datasets, face crops, model checkpoints, university records, access approvals, or dissertation text.

## Scope

The framework supports:

- preparation of paired face-crop manifests;
- identity and split overlap checks;
- baseline ResNet18 training;
- controlled JPEG, resize, blur, and Gaussian-noise tests;
- baseline-versus-augmentation comparisons;
- matched unseen-manipulation tests;
- reliability metrics and paired group-bootstrap analysis;
- generation of result plots;
- command-line and pytest-based validation.

## Repository layout

```text
src/image_deepfake_framework/
  implementation scripts for the research pipeline

tests/
  pytest test suite

templates/
  example metadata and video metadata formats

requirements.txt
requirements-training.txt
```

## Environment

Use Python 3.12 for the training environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-training.txt
```

## Quick start

Prepare a manifest:

```bash
python src/image_deepfake_framework/prepare_manifest.py --help
```

Apply controlled image degradations:

```bash
python src/image_deepfake_framework/apply_corruptions.py --help
```

Train the baseline or augmented configuration:

```bash
python src/image_deepfake_framework/train_classifier.py --help
```

Evaluate predictions:

```bash
python src/image_deepfake_framework/evaluate_predictions.py --help
```

Generate result plots:

```bash
python src/image_deepfake_framework/plot_results.py --help
```

Run tests:

```bash
python -m pytest tests -q
```

## Data and release policy

Benchmark datasets and restricted face-crop images are not included. Obtain and use datasets only under their applicable licences and approval conditions. Do not commit raw media, extracted face crops, checkpoints, credentials, approval records, or personal information.

## Hardware

The implementation was tested on macOS with Apple MPS. It can also be run on compatible CPU or CUDA systems by selecting the appropriate runtime arguments.

## Licence

The source code is released under the MIT Licence. Dataset licences and project terms do not automatically grant permission to redistribute extracted media or derived face crops.
