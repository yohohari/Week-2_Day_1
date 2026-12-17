# Week 2 - Day 1: Machine Learning

## Overview

This project focuses on fundamental Machine Learning concepts and the implementation of supervised learning algorithms using Python and Scikit-learn.

## Concepts Covered

- Supervised vs. unsupervised learning
- Machine Learning workflow
- Train, validation, and test splits
- Overfitting and underfitting
- Bias-variance tradeoff
- Cross-validation
- Data leakage
- Linear, Ridge, and Lasso regression
- Logistic regression
- Classification probabilities
- Decision thresholds

---

## Task 1: Splits and the Overfitting Experiment

### Objective

Understand how different Decision Tree depths affect training and validation accuracy.

### Implementation

- Loaded the built-in Breast Cancer dataset from Scikit-learn.
- Printed the dataset shape and class distribution.
- Split the dataset into:
  - Training: 60%
  - Validation: 20%
  - Testing: 20%
- Used `train_test_split()` twice with `random_state=42`.
- Trained Decision Tree Classifiers with the following depths:
  - `max_depth=1`
  - `max_depth=3`
  - `max_depth=5`
  - `max_depth=10`
  - `max_depth=None`
- Compared training and validation accuracy.
- Plotted Decision Tree depth vs. accuracy.
- Identified where overfitting begins.

### Key Learnings

- Shallow trees may underfit the data.
- Deeper trees can memorize training data.
- Overfitting occurs when training accuracy increases while validation performance stops improving or decreases.
- A separate test set provides an unbiased final evaluation.

---

## Task 2: Cross-Validation and Data Leakage

### Objective

Understand K-Fold Cross-Validation and demonstrate the impact of data leakage.

### Implementation

- Applied `cross_val_score(cv=5)` using Logistic Regression.
- Printed all five cross-validation scores.
- Calculated the mean and standard deviation.
- Demonstrated data leakage by applying `StandardScaler` before splitting.
- Implemented the correct approach by fitting the scaler only on training data.
- Compared the results of both approaches.

### Supervised vs. Unsupervised Learning

| Problem | Learning Type |
|---|---|
| Spam detection | Supervised |
| Customer segmentation | Unsupervised |
| House price prediction | Supervised |
| Anomaly detection | Unsupervised (commonly) |

### Machine Learning Workflow

1. **Collect:** Gather relevant data.
2. **Clean:** Handle missing values, duplicates, and inconsistencies.
3. **Split:** Divide data into training, validation, and testing sets.
4. **Train:** Build the machine learning model.
5. **Evaluate:** Measure model performance using suitable metrics.
6. **Improve:** Tune parameters and improve model performance.
7. **Deploy:** Make the trained model available for real-world use.

---

## Task 3: Linear, Ridge, and Lasso Regression

### Objective

Understand regression algorithms, coefficients, and regularization techniques.

### Implementation

- Loaded the Diabetes dataset from Scikit-learn.
- Split the dataset into 80% training and 20% testing.
- Trained a Linear Regression model.
- Printed the five largest coefficients with their feature names.
- Trained Ridge Regression with `alpha=1.0`.
- Trained Lasso Regression with `alpha=0.1`.
- Compared model coefficients and test RMSE.
- Counted the number of Lasso coefficients that became exactly zero.

### Models Used

| Model | Description |
|---|---|
| Linear Regression | Predicts continuous values using a linear relationship. |
| Ridge Regression | Uses L2 regularization to reduce coefficient magnitude. |
| Lasso Regression | Uses L1 regularization and can eliminate less important features. |

### Key Learnings

- Coefficients represent the relationship between input features and predicted output.
- Ridge reduces large coefficient values.
- Lasso can make some coefficients exactly zero.
- RMSE measures the difference between actual and predicted output.

---

## Task 4: Logistic Regression and Probabilities

### Objective

Understand binary classification, multi-class classification, and prediction probabilities.

### Binary Classification

- Loaded the Breast Cancer dataset.
- Trained a Logistic Regression model.
- Calculated classification accuracy.
- Used `predict_proba()` to obtain probabilities for the first five test samples.
- Compared predicted classes with prediction probabilities.
- Changed the decision threshold from 0.5 to 0.3 and observed the prediction changes.

### Multi-Class Classification

- Loaded the Iris dataset.
- Trained a multi-class Logistic Regression model.
- Generated probability predictions for three flower samples.
- Compared probabilities across different flower classes.

### Key Learnings

- Logistic Regression is used for classification problems.
- `predict()` returns the predicted class.
- `predict_proba()` returns the probability of each class.
- Decision thresholds control how probabilities are converted into class predictions.
- Probabilities provide more information about model confidence than class labels alone.

---

## Bonus Challenge: Decision Threshold Analysis

- Tested classification thresholds from 0.1 to 0.9.
- Counted the number of positive predictions at each threshold.
- Plotted threshold vs. number of positive predictions.
- Observed how changing the threshold affects classification results.

---

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Jupyter Notebook

## Datasets Used

- Breast Cancer Wisconsin Dataset
- Diabetes Dataset
- Iris Dataset

All datasets were loaded directly from `sklearn.datasets`.

## Overall Learning Outcomes

By completing these tasks, I gained practical experience in:

- Understanding the complete Machine Learning workflow.
- Splitting datasets correctly.
- Identifying overfitting and underfitting.
- Applying cross-validation.
- Understanding and preventing data leakage.
- Implementing Linear, Ridge, and Lasso regression.
- Understanding Logistic Regression.
- Working with prediction probabilities and decision thresholds.

## Project Status

**Week 2 - Day 1: Machine Learning Practice Completed**
