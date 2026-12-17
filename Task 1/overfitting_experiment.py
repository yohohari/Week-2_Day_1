from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


OUTPUT_DIR = Path(__file__).resolve().parent


def main():
    data = load_breast_cancer()
    X, y = data.data, data.target

    print(f"Dataset shape: {X.shape}")
    for class_index, count in enumerate(__import__("numpy").bincount(y)):
        print(f"Class {class_index} ({data.target_names[class_index]}): {count}")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, random_state=42, stratify=y
    )
    X_validation, X_test, y_validation, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    print(
        "Split sizes: "
        f"train={X_train.shape[0]}, validation={X_validation.shape[0]}, test={X_test.shape[0]}"
    )

    depths = [1, 3, 5, 10, None]
    train_accuracies = []
    validation_accuracies = []

    for depth in depths:
        model = DecisionTreeClassifier(max_depth=depth, random_state=42)
        model.fit(X_train, y_train)
        train_accuracies.append(model.score(X_train, y_train))
        validation_accuracies.append(model.score(X_validation, y_validation))

    print("\nDepth | Train accuracy | Validation accuracy")
    for depth, train_accuracy, validation_accuracy in zip(
        depths, train_accuracies, validation_accuracies
    ):
        print(
            f"{'None' if depth is None else depth:>5} | "
            f"{train_accuracy:.4f}         | {validation_accuracy:.4f}"
        )

    # The smallest depth at which train accuracy rises above validation accuracy
    # by at least 0.02 is used as the practical overfitting start in this experiment.
    overfitting_index = next(
        (
            index
            for index, (train_accuracy, validation_accuracy) in enumerate(
                zip(train_accuracies, validation_accuracies)
            )
            if train_accuracy - validation_accuracy >= 0.02
        ),
        None,
    )

    labels = ["None" if depth is None else str(depth) for depth in depths]
    x_positions = range(len(depths))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x_positions, train_accuracies, marker="o", label="Train accuracy")
    ax.plot(x_positions, validation_accuracies, marker="o", label="Validation accuracy")
    ax.set_xticks(list(x_positions), labels)
    ax.set_xlabel("Tree depth (None = unlimited)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)

    if overfitting_index is not None:
        ax.axvline(
            overfitting_index,
            color="red",
            linestyle="--",
            linewidth=1.5,
            label="Overfitting begins",
        )

    ax.legend()
    ax.set_title("Decision Tree Depth vs Accuracy")
    fig.tight_layout()
    plot_path = OUTPUT_DIR / "depth_vs_accuracy.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\nPlot saved to {plot_path}")

    with (OUTPUT_DIR / "results.txt").open("w", encoding="utf-8") as output:
        output.write("Depth | Train accuracy | Validation accuracy\n")
        for depth, train_accuracy, validation_accuracy in zip(
            depths, train_accuracies, validation_accuracies
        ):
            output.write(
                f"{'None' if depth is None else depth} | "
                f"{train_accuracy:.4f} | {validation_accuracy:.4f}\n"
            )
        output.write("\nWhy a separate test set is needed:\n")
        output.write(
            "1. A separate test set gives an unbiased estimate of performance after model and hyperparameter selection.\n"
        )
        output.write(
            "2. Validation accuracy may overestimate generalization because it influences which depth and settings are chosen.\n"
        )
        output.write(
            "3. Keeping test data untouched until final evaluation reduces optimistic bias and provides a realistic measure for unseen data.\n"
        )


if __name__ == "__main__":
    main()
