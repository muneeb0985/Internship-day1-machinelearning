
# Iris Flower Classification Using K-Nearest Neighbors (KNN)

<div align="center">

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn&logoColor=white)
![Algorithm](https://img.shields.io/badge/Algorithm-KNN-purple)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

**A Machine Learning Classification Project**

A machine learning project developed during my internship to classify iris flowers into their respective species using the K-Nearest Neighbors (KNN) algorithm.

</div>

---

## Table of Contents

- [Overview](#overview)
- [Project Objectives](#project-objectives)
- [Dataset](#dataset)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [How It Works](#how-it-works)
- [Model Configuration](#model-configuration)
- [Results and Evaluation](#results-and-evaluation)
- [Future Improvements](#future-improvements)
- [Learning Outcomes](#learning-outcomes)
- [License](#license)

---

## Overview

The **Iris Flower Classification** project implements a supervised machine learning model using the K-Nearest Neighbors (KNN) classification algorithm.

The objective is to predict the species of an iris flower based on four numerical measurements:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

The model uses the KNN algorithm to identify the nearest data points to a given flower sample and predicts its species based on the labels of its neighboring observations.

This project demonstrates the fundamental concepts of machine learning, including dataset preparation, model training, classification, prediction, and performance evaluation.

## Project Objectives

- Understand the fundamentals of supervised machine learning.
- Implement the K-Nearest Neighbors classification algorithm using Scikit-learn.
- Load and prepare a dataset for machine learning.
- Split data into training and testing sets.
- Train a classification model and generate predictions.
- Evaluate model performance using classification accuracy.

## Dataset

The project uses the classic **Iris Flower Dataset**, which is loaded directly through Scikit-learn.

```python
from sklearn.datasets import load_iris

iris = load_iris()
```

### Dataset Overview

| Property | Description |
|---|---|
| Dataset Name | Iris Dataset |
| Total Samples | 150 |
| Input Features | 4 |
| Target Classes | 3 |
| Problem Type | Multi-class Classification |
| Data Type | Numerical |

### Input Features

| Feature | Description |
|---|---|
| Sepal Length | Length of the flower's sepal |
| Sepal Width | Width of the flower's sepal |
| Petal Length | Length of the flower's petal |
| Petal Width | Width of the flower's petal |

### Target Classes

The dataset contains three iris flower species:

| Label | Species |
|---|---|
| 0 | Iris-setosa |
| 1 | Iris-versicolor |
| 2 | Iris-virginica |

## Tech Stack

| Technology | Purpose |
|---|---|
| Python 3.x | Primary programming language |
| Scikit-learn | Dataset loading, model training, prediction, and evaluation |

### Libraries Used

- `sklearn.datasets` – Loads the Iris dataset.
- `sklearn.model_selection` – Splits the dataset into training and testing sets.
- `sklearn.neighbors` – Implements the KNN classification algorithm.
- `sklearn.metrics` – Evaluates model performance using accuracy.

## Project Structure

```text
iris-knn-classifier/
│
├── iris_knn.py       # Main KNN classification implementation
├── README.md         # Project documentation
└── requirements.txt  # Project dependencies (optional)
```

## Installation

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/iris-knn-classifier.git
```

### 2. Navigate to the Project Directory

```bash
cd iris-knn-classifier
```

### 3. Install Dependencies

```bash
pip install scikit-learn
```

Alternatively, create a `requirements.txt` file containing:

```text
scikit-learn
```

Then install the dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the Python script using the following command:

```bash
python iris_knn.py
```

The script will:

1. Load the Iris dataset.
2. Separate input features and target labels.
3. Divide the dataset into training and testing sets.
4. Initialize and train the KNN classifier.
5. Generate predictions for the testing data.
6. Calculate and display the model's accuracy.

## How It Works

The project follows a standard supervised machine learning workflow.

### Machine Learning Workflow

```text
        Iris Dataset
              |
              v
       Feature Selection
              |
              v
        Data Splitting
              |
       +------+------+
       |             |
       v             v
   Training Data  Testing Data
       |
       v
  KNN Model (k=5)
       |
       v
   Model Training
       |
       v
   Model Prediction
       |
       v
  Accuracy Evaluation
```

### Implementation

The following code demonstrates the complete classification workflow:

```python
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# Load dataset
iris = load_iris()

X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Initialize KNN classifier
model = KNeighborsClassifier(n_neighbors=5)

# Train model
model.fit(X_train, y_train)

# Generate predictions
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print(f"KNN Model Accuracy: {accuracy * 100:.2f}%")
```

### Implementation Steps

**1. Dataset Loading**

Load the Iris dataset using `load_iris()` and separate the input features (`X`) from the target labels (`y`).

**2. Data Splitting**

Divide the dataset into two parts:

- 80% for training the model.
- 20% for testing the model.

**3. Model Initialization**

Create a KNN classifier with `n_neighbors=5`.

This means the algorithm considers the five nearest data points when predicting the species of a flower.

**4. Model Training**

Use the `fit()` method to provide the training data to the classifier.

**5. Prediction**

Use the `predict()` method to predict the species of flowers in the testing dataset.

**6. Performance Evaluation**

Use `accuracy_score()` to compare the predicted labels with the actual labels and calculate the model's accuracy.

## Model Configuration

The following configuration was used for the KNN classifier:

| Parameter | Value |
|---|---|
| Algorithm | K-Nearest Neighbors |
| Number of Neighbors (k) | 5 |
| Distance Metric | Euclidean (Default) |
| Training Data | 80% |
| Testing Data | 20% |
| Random State | 42 |

### Understanding KNN

K-Nearest Neighbors is a supervised machine learning algorithm used for classification and regression problems.

For classification, it works by:

1. Calculating the distance between a new data point and existing training samples.
2. Identifying the nearest `k` neighbors.
3. Checking the classes of those neighbors.
4. Assigning the class with the highest number of votes.

In this project, the value of `k` is set to 5, so the model considers the five nearest neighbors when classifying a flower.

## Results and Evaluation

<div align="center">

### Model Accuracy

# 80.00%

![Accuracy](https://img.shields.io/badge/Accuracy-80%25-brightgreen)

</div>

The KNN classifier achieved **80% accuracy** on the testing dataset.

### Evaluation Summary

| Metric | Result |
|---|---|
| Total Dataset Samples | 150 |
| Training Samples | 120 |
| Testing Samples | 30 |
| Correct Predictions | 24 |
| Incorrect Predictions | 6 |
| Model Accuracy | 80.00% |

The result demonstrates how KNN can classify iris flowers using their physical measurements.

The model uses the distance between flower samples to identify similar observations and predict their corresponding species.

**Note:** The reported accuracy is based on the selected 80/20 train-test split and random state. Performance may vary with different data splits and model configurations.

## Future Improvements

The project can be extended with the following improvements:

- **Hyperparameter Tuning:** Experiment with different values of `k` to identify a suitable number of neighbors.
- **Cross-Validation:** Use k-fold cross-validation to obtain a more reliable estimate of model performance.
- **Confusion Matrix:** Analyze correct and incorrect predictions for each flower species.
- **Data Visualization:** Visualize feature distributions and classification results using Matplotlib or Seaborn.
- **Feature Scaling:** Apply standardization or normalization to investigate its effect on distance-based classification.
- **Model Comparison:** Compare KNN with other classification algorithms, such as Support Vector Machine (SVM), Decision Tree, and Logistic Regression.
- **Classification Metrics:** Evaluate the model using precision, recall, and F1-score in addition to accuracy.

## Learning Outcomes

Through this project, I gained practical experience with:

- Understanding supervised machine learning.
- Working with built-in datasets in Scikit-learn.
- Preparing numerical data for classification.
- Splitting datasets into training and testing sets.
- Implementing the K-Nearest Neighbors algorithm.
- Understanding distance-based classification.
- Training machine learning models.
- Generating predictions on unseen testing samples.
- Evaluating classification performance using accuracy.

## License

This project is available for educational and learning purposes.

---

<div align="center">

**Developed as part of my internship and machine learning learning journey.**

</div>
