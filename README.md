# Iris Flower Classification Using K-Nearest Neighbors (KNN)

<div align="center">

<img src="https://img.shields.io/badge/Python-3.x-blue" alt="Python">
<img src="https://img.shields.io/badge/scikit--learn-ML-orange" alt="Scikit-learn">
<img src="https://img.shields.io/badge/status-completed-brightgreen" alt="Status">

</div>

<p align="center">
  A machine learning project developed during my internship to classify iris flowers into their respective species using the K-Nearest Neighbors (KNN) classification algorithm.
</p>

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

This project implements a K-Nearest Neighbors (KNN) classifier using the classic Iris dataset to predict flower species based on four numerical measurements: sepal length, sepal width, petal length, and petal width.

The model learns patterns from the training data and classifies previously unseen flower samples by identifying their nearest neighboring observations.

## Dataset

The Iris dataset is loaded directly using `sklearn.datasets.load_iris()`.

It consists of 150 samples, four numerical features, and three target classes.

| Label | Species |
|---|---|
| 0 | Iris-setosa |
| 1 | Iris-versicolor |
| 2 | Iris-virginica |

## Tech Stack

- **Python 3.x:** Used as the primary programming language for implementing the classification model.
- **Scikit-learn:** Used for dataset loading, model training, predictions, and performance evaluation.

## Installation

Clone the repository and install the required dependency:

```bash
git clone https://github.com/your-username/iris-knn-classifier.git
cd iris-knn-classifier
pip install scikit-learn
```

## Usage

Execute the following command to run the project:

```bash
python iris_knn.py
```

The script loads the dataset, trains the KNN classifier, generates predictions, and displays the model's accuracy.

## How It Works

The project follows a simple machine learning workflow, from dataset preparation to model evaluation.

### Implementation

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

### Implementation Steps

1. **Dataset Loading:** Load the Iris dataset and separate the input features (`X`) from the target labels (`y`).
2. **Data Splitting:** Divide the dataset into 80% training data and 20% testing data.
3. **Model Initialization:** Initialize a KNN classifier with `k=5`, meaning the model considers the five nearest neighbors when making predictions.
4. **Model Training:** Train the classifier using the prepared training dataset.
5. **Prediction:** Generate predictions for the flower samples in the testing dataset.
6. **Performance Evaluation:** Calculate the model's accuracy by comparing predicted labels with the actual target values.

## Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | K-Nearest Neighbors (KNN) |
| Number of Neighbors (k) | 5 |
| Distance Metric | Euclidean (Default) |
| Training/Testing Split | 80% / 20% |
| Random State | 42 |

## Results

<div align="center">

<h3>Model Accuracy: 100.00%</h3>

<img src="https://img.shields.io/badge/Accuracy-100%25-brightgreen" alt="Model Accuracy">

</div>

The classifier successfully predicted all 30 samples in the testing dataset.

This result demonstrates the effectiveness of KNN on the Iris dataset, as its flower species can be distinguished using their physical measurements, particularly petal dimensions.

The 100% accuracy reflects the selected train-test split and does not guarantee the same performance on other datasets or unseen samples.

## Future Improvements

- **Hyperparameter Tuning:** Experiment with different values of `k` and visualize the relationship between the number of neighbors and model accuracy.
- **Cross-Validation:** Apply cross-validation to obtain a more reliable estimate of model performance.
- **Confusion Matrix:** Implement a confusion matrix to evaluate classification performance for each individual species.
- **Model Comparison:** Compare KNN performance against other classification algorithms, such as Support Vector Machine (SVM), Decision Tree, and Logistic Regression.

## License

This project is available for educational and learning purposes.
