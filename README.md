
# Iris Flower Classification Using K-Nearest Neighbors (KNN) 🌸

<div align="center">

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn&logoColor=white)
![Algorithm](https://img.shields.io/badge/Algorithm-KNN-purple)
![Problem](https://img.shields.io/badge/Problem-Multi--Class%20Classification-blue)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

**A Supervised Machine Learning Classification Project**

A machine learning project developed during my internship to classify iris flowers into three different species using the K-Nearest Neighbors (KNN) algorithm.

</div>

---

## Table of Contents

- [Overview](#overview)
- [Project Objectives](#project-objectives)
- [Dataset](#dataset)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [How to Use](#how-to-use)
- [How It Works](#how-it-works)
- [Model Configuration](#model-configuration)
- [Results and Evaluation](#results-and-evaluation)
- [Future Improvements](#future-improvements)
- [Learning Outcomes](#learning-outcomes)
- [License](#license)

---

## Overview

**Iris Flower Classification** is a supervised machine learning project that uses the K-Nearest Neighbors (KNN) algorithm to predict the species of an iris flower based on its physical measurements.

The model uses four numerical features:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

KNN classifies a new flower by identifying the nearest data points in the training dataset and predicting its species based on the majority class among its neighbors.

This project demonstrates the fundamental machine learning workflow, including dataset loading, data preparation, model training, prediction, and performance evaluation.

## Project Objectives

- Understand the fundamentals of supervised machine learning.
- Implement the K-Nearest Neighbors classification algorithm using Scikit-learn.
- Load and prepare a dataset for machine learning.
- Split data into training and testing sets.
- Train a classification model.
- Generate predictions on unseen data.
- Evaluate model performance using classification accuracy.

## Dataset

The project uses the classic **Iris Flower Dataset**, loaded directly through Scikit-learn.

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
| Problem Type | Multi-Class Classification |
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

<AsyncImage query="Iris setosa iris versicolor iris virginica three flower species botanical comparison labeled" aspectRatio="16:9" width="100%" />

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.x | Primary programming language |
| Scikit-learn | Dataset loading, model training, prediction, and evaluation |

### Libraries Used

- `sklearn.datasets` – Loads the Iris dataset.
- `sklearn.model_selection` – Splits the dataset into training and testing sets.
- `sklearn.neighbors` – Implements the KNN classification algorithm.
- `sklearn.metrics` – Evaluates model performance using accuracy.

### Core Concepts Applied

- Supervised Machine Learning
- K-Nearest Neighbors (KNN)
- Multi-Class Classification
- Training and Testing Data
- Distance-Based Classification
- Model Prediction
- Performance Evaluation

## Project Structure

The project follows a simple structure with a main Python implementation file.

```text
iris-knn-classifier/
│
├── iris_knn.py
│
├── README.md
│
└── requirements.txt
```

### File Responsibilities

| File | Responsibility |
|---|---|
| `iris_knn.py` | Main implementation of the KNN classification workflow. |
| `README.md` | Project documentation and setup instructions. |
| `requirements.txt` | Contains the required Python dependencies. |

## Getting Started

Follow these steps to run the project locally.

### Requirements

- Python 3.x
- pip package manager
- Internet connection for installing dependencies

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

Alternatively, create a `requirements.txt` file:

```text
scikit-learn
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## How to Use

Run the Python script using:

```bash
python iris_knn.py
```

The script performs the following operations:

1. Loads the Iris dataset.
2. Separates input features and target labels.
3. Divides the dataset into training and testing sets.
4. Initializes the KNN classifier.
5. Trains the classification model.
6. Generates predictions for the testing data.
7. Calculates and displays the model's accuracy.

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
             +-----+-----+
             |           |
             v           v
        Training Data  Testing Data
             |
             v
        Initialize KNN
           (k = 5)
             |
             v
         Model Training
             |
             v
         Model Prediction
             |
             v
       Compare Predictions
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

For classification, it works through the following steps:

1. Calculate the distance between a new data point and existing training samples.
2. Identify the nearest `k` neighbors.
3. Check the classes of those neighbors.
4. Assign the class with the highest number of votes.

In this project, the value of `k` is set to 5, meaning the model considers the five nearest neighbors when classifying a flower.

<AsyncImage query="K nearest neighbors KNN classification algorithm educational diagram five nearest neighbors colored classes" aspectRatio="16:9" width="100%" />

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

The model calculates distances between flower samples to identify similar observations and predict their corresponding species.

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

*Building practical machine learning projects and strengthening fundamental concepts.*

</div>
