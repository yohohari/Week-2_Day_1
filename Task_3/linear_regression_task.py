import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split


def main():
    diabetes = load_diabetes(as_frame=True)
    X = diabetes.data
    y = diabetes.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    models = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.1),
    }

    results = []
    linear_coefficients = None
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        coefficients = model.coef_

        if name == "LinearRegression":
            linear_coefficients = coefficients

        zero_count = int(np.count_nonzero(coefficients == 0.0))
        results.append((name, rmse, zero_count))

    print("Five largest LinearRegression coefficients (by absolute value):")
    largest_indices = np.argsort(np.abs(linear_coefficients))[::-1][:5]
    for index in largest_indices:
        print(f"{diabetes.feature_names[index]}: {linear_coefficients[index]:.6f}")

    print("\nModel | Test RMSE | Number of zero coefficients")
    print("-" * 55)
    for name, rmse, zero_count in results:
        print(f"{name} | {rmse:.6f} | {zero_count}")

    print("\nCoefficient comparison:")
    print(f"{'Feature':<12} {'Linear':>12} {'Ridge':>12} {'Lasso':>12}")
    for index, feature_name in enumerate(diabetes.feature_names):
        print(
            f"{feature_name:<12} "
            f"{models['LinearRegression'].coef_[index]:>12.6f} "
            f"{models['Ridge'].coef_[index]:>12.6f} "
            f"{models['Lasso'].coef_[index]:>12.6f}"
        )

    print(
        "\nCoefficient interpretation:\n"
        "1. A coefficient is the estimated change in the target for a one-unit "
        "increase in that feature, holding the other features constant.\n"
        "2. Its sign indicates direction: positive values increase the predicted "
        "target and negative values decrease it.\n"
        "3. Coefficients for features with different units should not be compared "
        "directly; here the diabetes features are standardized, so relative "
        "magnitudes are more meaningful."
    )


if __name__ == "__main__":
    main()
