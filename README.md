# Iris Flower Classification using K-Nearest Neighbors (KNN)

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Status](https://img.shields.io/badge/status-completed-brightgreen)

A machine learning project built during my internship that classifies iris flowers into their species using the K-Nearest Neighbors (KNN) algorithm.

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Tech Stack](#tech-stack)
- [Installation](#installation)
- [Usage](#usage)
- [How It Works](#how-it-works)
- [Model Configuration](#model-configuration)
- [Results](#results)
- [Future Improvements](#future-improvements)
- [License](#license)

## Overview

This project trains a KNN classifier on the classic Iris dataset to predict flower species from four measurements: sepal length, sepal width, petal length, and petal width.

## Dataset

Loaded directly via `sklearn.datasets.load_iris()`. 150 samples, 4 features, 3 target classes:

| Label | Species |
|-------|-----------------|
| 0 | Iris-setosa |
| 1 | Iris-versicolor |
| 2 | Iris-virginica |

## Tech Stack

- Python 3.x
- scikit-learn

## Installation

```bash
git clone https://github.com/your-username/iris-knn-classifier.git
cd iris-knn-classifier
pip install scikit-learn
```

## Usage

```bash
python iris_knn.py
```
## How It Works

```python
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"KNN Model Accuracy: {accuracy * 100:.2f}%")
```

1. Load the Iris dataset (features `X`, labels `y`).
2. Split into 80% training / 20% testing data.
3. Train a `KNeighborsClassifier` with `k=5`.
4. Predict species on the test set.
5. Compute accuracy by comparing predictions to true labels.

## Model Configuration

| Parameter | Value |
|-----------|-------|
| Algorithm | K-Nearest Neighbors |
| k (neighbors) | 5 |
| Distance metric | Euclidean (default) |
| Train/test split | 80% / 20% |
| Random state | 42 |

## Results

```
KNN Model Accuracy: 100.00%
```

All 30 test samples were classified correctly. This is expected behavior for the Iris dataset, since its classes are well separated by petal measurements — not an error in the code.

## Future Improvements

- Test different values of `k` and plot accuracy vs. `k`
- Use cross-validation for a more robust accuracy estimate
- Add a confusion matrix for per-class performance
- Compare against other classifiers (SVM, Decision Tree, Logistic Regression)

## License

This project is for educational purposes as part of an internship program.
