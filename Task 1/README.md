# Decision Tree Overfitting Experiment

This task compares Decision Tree classifier accuracy at several maximum depths using the scikit-learn breast cancer dataset. It illustrates how increasing model complexity can improve training accuracy while validation accuracy levels off.

## Files

- `overfitting_experiment.py`: Runs the experiment and creates the plot and results file.
- `overfitting_experiment.ipynb`: Notebook version of the experiment.
- `depth_vs_accuracy.png`: Plot comparing training and validation accuracy.
- `results.txt`: Accuracy results and notes about a separate test set.
- `Week2_Day1_FirstHalf.pdf`: Task instructions or reference material.

## Requirements

- Python 3
- numpy
- matplotlib
- scikit-learn

Install dependencies if needed:

```bash
pip install numpy matplotlib scikit-learn
```

## Run

From this directory:

```bash
python overfitting_experiment.py
```

The script:

1. Loads the breast cancer dataset.
2. Splits the data into training, validation, and test subsets.
3. Trains decision trees with depths `1`, `3`, `5`, `10`, and unlimited depth.
4. Prints training and validation accuracies.
5. Saves `depth_vs_accuracy.png` and `results.txt`.

## Method

The data is split 60% for training and 40% for temporary data. The temporary data is split evenly into validation and test sets. The test set is not used to select the tree depth; it is reserved for a final, unbiased evaluation.

The test set should remain untouched during model selection. Validation accuracy can be optimistic because it is used to compare configurations and choose settings.
