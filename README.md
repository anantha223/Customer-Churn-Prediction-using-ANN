# Bank Customer Churn Prediction — ANN and Random Forest

## Overview
This project explores binary classification for bank customer churn using the Bank Customer Churn dataset. The original notebook contains a Random Forest experiment and a TensorFlow ANN exercise. A second notebook provides a reproducible pipeline-based comparison.

## Notebooks
- [Original ANN notebook](Customer%20Churn%20Prediction%20using%20ANN.ipynb) — initial exploration and neural-network training.
- [Professional pipeline notebook](Churn_ANN_Professional_Pipeline.ipynb) — training-only preprocessing, stratified holdout, ANN-style MLP and Random Forest comparison, ROC-AUC, average precision, precision, recall, F1, and saved model candidates.

## Dataset
Download the Bank Customer Churn dataset and place `Churn_Modelling.csv` beside the notebook. The expected target is `Exited`. Customer identifiers and surname are excluded from model features.

## Run
Open the professional notebook in Jupyter or Colab, install the listed dependencies, and run cells from top to bottom.

## Evaluation and limitations
Metrics are generated from the supplied dataset at runtime and are not hard-coded here. The holdout is used for reporting only; it should not be used to tune the decision threshold. A separate validation set and business costs are needed for threshold selection. This model is educational and should not be treated as a definitive assessment of an individual customer's future behavior.
