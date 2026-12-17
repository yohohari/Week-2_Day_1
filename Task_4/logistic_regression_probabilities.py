#!/usr/bin/env python
# coding: utf-8

# # Logistic Regression and Probabilities
# 
# Binary breast cancer classification, decision thresholds, and multiclass Iris probabilities.

# In[1]:


import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ## 1. Binary Logistic Regression: Breast Cancer

# In[2]:


cancer = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    cancer.data, cancer.target, test_size=0.25, random_state=42, stratify=cancer.target
)

cancer_model = Pipeline([
    ("scale", StandardScaler()),
    ("logistic", LogisticRegression(max_iter=1000))
])
cancer_model.fit(X_train, y_train)

y_pred = cancer_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Breast cancer test accuracy: {accuracy:.4f}")


# ### Probabilities for the first five test rows
# 
# The positive class is target 1 (`{cancer.target_names[1]}`), so the final probability column is the positive-class probability.

# In[3]:


proba = cancer_model.predict_proba(X_test)
positive_index = list(cancer_model.classes_).index(1)

five = pd.DataFrame({
    "actual": y_test[:5],
    "probability_class_0": proba[:5, list(cancer_model.classes_).index(0)],
    "probability_class_1": proba[:5, positive_index],
    "predict_proba_argmax": cancer_model.classes_[np.argmax(proba[:5], axis=1)],
    "predict": y_pred[:5]
})
print(five.to_string(index=True))
print("Rows where predict_proba argmax differs from predict:",
      np.sum(five["predict_proba_argmax"] != five["predict"]))


# ### 0.5 versus 0.3 decision threshold
# 
# The threshold rule assigns class 1 when its probability is at least the threshold.

# In[4]:


positive_probability = proba[:, positive_index]
threshold_05 = (positive_probability >= 0.5).astype(int)
threshold_03 = (positive_probability >= 0.3).astype(int)

threshold_comparison = pd.DataFrame({
    "actual": y_test,
    "probability_class_1": positive_probability,
    "predict_default_0.5": y_pred,
    "threshold_0.3": threshold_03
})
threshold_comparison["changed"] = threshold_comparison["predict_default_0.5"] != threshold_comparison["threshold_0.3"]

print("Positive predictions at 0.5:", int(threshold_05.sum()))
print("Positive predictions at 0.3:", int(threshold_03.sum()))
print("Rows whose prediction changed:", int(threshold_comparison["changed"].sum()))
print(threshold_comparison.head(10).to_string())


# ## 2. Multiclass Logistic Regression: Iris

# In[5]:


iris = load_iris()
X_train_i, X_test_i, y_train_i, y_test_i = train_test_split(
    iris.data, iris.target, test_size=0.25, random_state=42, stratify=iris.target
)

iris_model = Pipeline([
    ("scale", StandardScaler()),
    ("logistic", LogisticRegression(max_iter=1000))
])
iris_model.fit(X_train_i, y_train_i)
iris_proba = iris_model.predict_proba(X_test_i)
iris_pred = iris_model.predict(X_test_i)

iris_table = pd.DataFrame(
    iris_proba[:3],
    columns=[f"probability_{name}" for name in iris.target_names]
)
iris_table.insert(0, "flower", [f"Test row {i}" for i in range(3)])
iris_table["actual"] = [iris.target_names[v] for v in y_test_i[:3]]
iris_table["predict"] = [iris.target_names[v] for v in iris_pred[:3]]
iris_table["predict_proba_argmax"] = [iris.target_names[v] for v in iris_model.classes_[np.argmax(iris_proba[:3], axis=1)]]
print(iris_table.to_string(index=False))


# ## 3. Why probabilities are more useful than only a class label
# 
# Probabilities show confidence and help distinguish clear decisions from uncertain near-threshold cases.
# They support ranking and risk-based choices by quantifying how likely each possible outcome is.
# A threshold or cost policy can be changed without retraining whenever the acceptable false-positive/false-negative tradeoff changes.

# ## Bonus: positive predictions across thresholds

# In[6]:


thresholds = np.arange(0.1, 1.0, 0.1)
positive_counts = [(positive_probability >= threshold).sum() for threshold in thresholds]

threshold_counts = pd.DataFrame({"threshold": thresholds, "positive_predictions": positive_counts})
print(threshold_counts.to_string(index=False))

plt.figure(figsize=(8, 5))
plt.plot(thresholds, positive_counts, marker="o")
plt.xlabel("Decision threshold")
plt.ylabel("Number of positive predictions")
plt.title("Breast Cancer Positive Predictions vs. Threshold")
plt.xticks(thresholds)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("threshold_positive_predictions.png", dpi=150, bbox_inches="tight")

