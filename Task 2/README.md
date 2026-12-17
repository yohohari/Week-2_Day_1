# Cross-Validation and Data Leakage

This task demonstrates k-fold cross-validation, data leakage during preprocessing,
supervised versus unsupervised learning, and a basic machine learning workflow.

## Contents

- `cross_validation_task.ipynb` - main notebook
- `cross_validation_task.py` - equivalent Python script
- `output.png` - saved task output
- `Week2_Day1_FirstHalf.pdf` - task reference

## Notebook Topics

- Logistic Regression with 5-fold cross-validation
- Cross-validation scores, mean, and standard deviation
- Incorrect scaling before splitting (demonstrates data leakage)
- Correct scaling fitted only on training data
- Supervised and unsupervised classifications
- ML workflow: collect -> clean -> split -> train -> evaluate -> improve -> deploy

## Requirements

- Python 3
- Jupyter Notebook or JupyterLab
- scikit-learn

Install scikit-learn if it is not already available:

```bash
pip install scikit-learn notebook
```

## Run

Open the notebook:

```bash
jupyter notebook cross_validation_task.ipynb
```

Run all cells from top to bottom. The notebook uses the built-in breast cancer
dataset from scikit-learn, so no external dataset download is required.

The cross-validation and score values may vary slightly depending on software
versions and model settings.
