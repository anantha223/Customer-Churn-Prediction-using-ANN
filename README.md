# Bank Customer Churn Prediction | ANN & Random Forest

A machine learning project that predicts whether a bank customer is likely to leave the bank. The repository includes an initial TensorFlow/Keras ANN experiment and a more reproducible comparison pipeline using a feed-forward neural-network baseline and Random Forest.

## Project overview

Customer churn affects customer retention and business revenue. This project uses customer demographics, account details, and product activity to classify the target column `Exited`:

- `0` — customer stays
- `1` — customer leaves

The Bank Customer Churn dataset contains **10,000 records** and 14 original columns. The professional pipeline removes row number, customer ID, and surname from the model features and reports a churn rate of **20.37%** in the inspected dataset.

## Project structure

```text
Customer-Churn-Prediction-using-ANN/
├── Churn_ANN_Professional_Pipeline.ipynb
├── Customer Churn Prediction using ANN.ipynb
├── scripts/
│   └── validate_notebooks.py
├── .github/
│   └── workflows/
│       └── notebook-validation.yml
└── README.md
```

## Notebooks

| Notebook | Purpose |
|---|---|
| [Professional pipeline](Churn_ANN_Professional_Pipeline.ipynb) | Recommended notebook. Compares a scikit-learn MLP (feed-forward neural network) with Random Forest using a consistent preprocessing pipeline and a stratified train/validation/test split. |
| [Original ANN experiment](Customer%20Churn%20Prediction%20using%20ANN.ipynb) | Earlier TensorFlow/Keras ANN experiment with training history, classification metrics, and sample predictions. |

## Workflow

1. Load and inspect the customer churn dataset.
2. Separate the target (`Exited`) from input features.
3. Exclude identifier columns from model training.
4. Split the data into training, validation, and untouched test sets using stratification.
5. Impute missing values, scale numeric features, and one-hot encode categorical features inside a preprocessing pipeline.
6. Train and compare the MLP neural-network baseline and Random Forest.
7. Evaluate the selected model on the holdout test set.
8. Save the complete preprocessing-and-model pipeline with Joblib.

## Holdout results

The following values are recorded in the professional notebook's executed test-set output. The selected model is **Random Forest**, chosen by holdout ROC-AUC.

| Metric | Result |
|---|---:|
| Accuracy | 0.86 |
| ROC-AUC | 0.8532 |
| Average Precision | 0.6729 |
| Churn-class precision | 0.76 |
| Churn-class recall | 0.45 |
| Churn-class F1-score | 0.56 |

The holdout contains 2,000 records, including 407 customers in the churn class. These results are a baseline for this dataset and split; they are not a guarantee of performance on new banking data.

## Dataset setup

Download the **Bank Customer Churn / Churn Modelling** CSV dataset and place the file named `Churn_Modelling.csv` in the repository root, next to the notebooks.

The CSV is not included in this repository. The professional notebook checks for the file and displays an error with the expected filename if it is missing.

## Run the project

### Option 1: Google Colab

1. Open the [professional pipeline notebook](Churn_ANN_Professional_Pipeline.ipynb) in GitHub.
2. Select **Open in Colab** (or upload the notebook to Colab).
3. Upload `Churn_Modelling.csv` to the Colab session.
4. Run the cells from top to bottom.

### Option 2: Jupyter Notebook

Use Python 3.10 or 3.11 and install the notebook dependencies:

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

Place `Churn_Modelling.csv` in the repository root, start Jupyter, and run `Churn_ANN_Professional_Pipeline.ipynb` from top to bottom.

## Reproducibility and validation

- A fixed random seed (`42`) is used in the professional pipeline.
- Preprocessing is fitted within the training pipeline to reduce data leakage.
- The test split is held back for final evaluation.
- A GitHub Actions workflow checks notebook JSON structure and Python syntax when notebooks or the validator change.

## Limitations

- The results depend on the supplied dataset and the selected train/test split.
- The default probability threshold of 0.5 may not be appropriate for every retention use case. Threshold selection should use a separate validation process and business costs.
- The model identifies statistical patterns; it does not establish why an individual customer leaves.
- This is an educational portfolio project, not a production banking decision system.

## Technologies

Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · TensorFlow/Keras (original experiment) · Joblib · Jupyter Notebook · GitHub Actions

---

**Author:** [Anantha Reddy Gorla](https://github.com/anantha223)
