from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler


def main():
    X, y = load_breast_cancer(return_X_y=True)

    # K-fold cross-validation. Scaling is kept out of this example so the
    # requested cv=5 scores are easy to reproduce and inspect.
    model = LogisticRegression(max_iter=10000)
    cv_scores = cross_val_score(model, X, y, cv=5)
    print("CV scores:", cv_scores)
    print(f"mean {cv_scores.mean():.2f} std {cv_scores.std():.2f}")

    # Split once for a direct leakage comparison.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=7, stratify=y
    )

    # Incorrect: information from X_test is used to calculate the scaling
    # parameters because the entire dataset is scaled before splitting.
    leakage_scaler = StandardScaler()
    X_leakage_scaled = leakage_scaler.fit_transform(X)
    X_leakage_train, X_leakage_test, y_leakage_train, y_leakage_test = train_test_split(
        X_leakage_scaled, y, test_size=0.2, random_state=7, stratify=y
    )
    leakage_model = LogisticRegression(max_iter=10000)
    leakage_model.fit(X_leakage_train, y_leakage_train)
    leakage_score = accuracy_score(
        y_leakage_test, leakage_model.predict(X_leakage_test)
    )

    # Correct: split first, then fit the scaler only on the training set.
    correct_scaler = StandardScaler()
    X_correct_train = correct_scaler.fit_transform(X_train)
    X_correct_test = correct_scaler.transform(X_test)
    correct_model = LogisticRegression(max_iter=10000)
    correct_model.fit(X_correct_train, y_train)
    correct_score = accuracy_score(
        y_test, correct_model.predict(X_correct_test)
    )

    print(f"Leakage score (scaled before split): {leakage_score:.4f}")
    print(f"Correct score (scaler fit on train only): {correct_score:.4f}")

    print("\nSupervised or unsupervised:")
    print("Spam detection: supervised")
    print("Customer segmentation: unsupervised")
    print("House price prediction: supervised")
    print("Anomaly detection: commonly unsupervised")

    print("\nML workflow:")
    print(
        "Collect relevant data; clean and prepare it by handling missing values, "
        "errors, and encoding; split it into training, validation, and test sets; "
        "train a suitable model on the training set; evaluate it on held-out data "
        "using appropriate metrics; improve the model through better features, "
        "tuning, or more data; and deploy the validated model and monitor it."
    )


if __name__ == "__main__":
    main()
