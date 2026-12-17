# Logistic Regression and Probabilities

This project demonstrates binary and multiclass logistic regression using scikit-learn.

## Requirements

- Python 3
- NumPy
- pandas
- matplotlib
- scikit-learn
- Jupyter Notebook (optional, for the `.ipynb` file)

## Setup

If a virtual environment is not already configured, create and activate it:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy pandas matplotlib scikit-learn jupyter
```

## Run

Run the Python script:

```powershell
python logistic_regression_probabilities.py
```

Or open and run the notebook:

```powershell
jupyter notebook logistic_regression_probabilities.ipynb
```

## What the project does

- Loads the breast cancer dataset and trains a binary Logistic Regression model.
- Prints test accuracy.
- Uses `predict_proba` to show probabilities for the first five test rows.
- Compares `predict_proba` argmax predictions with `predict`.
- Compares positive predictions using thresholds of 0.5 and 0.3.
- Loads the Iris dataset and trains a multiclass Logistic Regression model.
- Prints a probability table for three Iris test flowers.
- Plots and saves positive-prediction counts for thresholds from 0.1 to 0.9.

## Main files

- `logistic_regression_probabilities.ipynb` - Jupyter notebook submission.
- `logistic_regression_probabilities.py` - standalone Python script.
- `threshold_positive_predictions.png` - generated threshold plot.
- `pasted_threshold_code.png` - saved pasted code screenshot.

## Output

The script prints:

- Breast cancer test accuracy.
- A five-row breast cancer probability table.
- The 0.5 and 0.3 threshold comparison.
- A three-row Iris probability table.
- Threshold-versus-positive-prediction counts.

It also saves `threshold_positive_predictions.png` in the project directory.
