# Advanced Machine Learning (MSc Data Science) – Assignments

This repository contains my completed assignments for the Advanced Machine Learning course in my Data Science master's program.

Note: the assignment reports are in Italian; I will translate them soon.

## Repository structure

- `Stefano_Biondi_839358_assignment1/`
  - `Stefano_Biondi_839358_assignment1.py`: tabular classification pipeline with preprocessing (scaling + one-hot), SMOTE oversampling, and a dense neural network with early stopping and model checkpoints.
  - `Stefano_Biondi_839358_assignment1.pdf`: assignment report.
- `Stefano_Biondi_839358_assignment2/`
  - `Stefano_Biondi_839358_assignment2.py`: three exercises on letter recognition: a deep MLP classifier, a 1-layer autoencoder with t-SNE visualization, and a classifier on encoded features.
  - `Stefano_Biondi_839358_assignment2.pdf`: assignment report.
- `Stefano_Biondi_839358_assignment3/`
  - `Stefano_Biondi_839358_assignment3.py`: CNN on MNIST with preprocessing, training, validation, and evaluation using the best checkpoint.
  - `Stefano_Biondi_839358_assignment3.pdf`: assignment report.
- `Stefano_Biondi_839358_assignment4/`
  - `Stefano_Biondi_839358_assignment4.py`: image classification using VGG16 feature extraction, PCA, and classical classifiers (Gradient Boosting, Linear SVC) on a 5-class subset of Caltech-101.
  - `Stefano_Biondi_839358_assignment4.pdf`: assignment report.

## Requirements

The code was developed with Keras/TensorFlow and standard scientific Python libraries. Depending on the assignment, you may need:

- Python 3.x
- `numpy`, `pandas`, `matplotlib`, `scikit-learn`
- `tensorflow` / `keras`
- `imblearn` (for SMOTE in assignment 1)
- `opencv-python`, `Pillow`, `seaborn`, `skimage` (assignment 4)

## Notes on data and paths

Some scripts use local paths (e.g., `C:\Users\...`) and assume datasets or files that are not included here. You may need to:

- adjust file paths
- download datasets (e.g., MNIST via Keras, Caltech-101 subset)
- create expected folders (e.g., `Models/` for checkpoints)

## How to run

Each assignment is self-contained. From the repository root:

```bash
python Stefano_Biondi_839358_assignment1/Stefano_Biondi_839358_assignment1.py
python Stefano_Biondi_839358_assignment2/Stefano_Biondi_839358_assignment2.py
python Stefano_Biondi_839358_assignment3/Stefano_Biondi_839358_assignment3.py
python Stefano_Biondi_839358_assignment4/Stefano_Biondi_839358_assignment4.py
```

You may need to update dataset paths or environment dependencies before running.
