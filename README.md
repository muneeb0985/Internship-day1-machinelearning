# 🌸 Iris Flower Classification Using K-Nearest Neighbors (KNN)

::: {align="center"}
![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Algorithm](https://img.shields.io/badge/Algorithm-KNN-7952B3?style=for-the-badge)
![Problem](https://img.shields.io/badge/Problem-Multi--Class%20Classification-0D6EFD?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Completed-198754?style=for-the-badge)

**A Supervised Machine Learning Classification Project**

A beginner-friendly machine learning project developed during my
internship to classify iris flowers into three species using the
**K-Nearest Neighbors (KNN)** algorithm.
:::

------------------------------------------------------------------------

## Table of Contents

-   [Overview](#overview)
-   [Problem Statement](#problem-statement)
-   [Project Objectives](#project-objectives)
-   [Dataset](#dataset)
-   [Technology Stack](#technology-stack)
-   [Project Structure](#project-structure)
-   [Getting Started](#getting-started)
-   [How the Project Works](#how-the-project-works)
-   [KNN Algorithm](#knn-algorithm)
-   [Model Configuration](#model-configuration)
-   [Results and Evaluation](#results-and-evaluation)
-   [Future Improvements](#future-improvements)
-   [Learning Outcomes](#learning-outcomes)
-   [License](#license)

------------------------------------------------------------------------

## Overview

**Iris Flower Classification** is a supervised machine learning project
that predicts the species of an iris flower from four physical
measurements.

The project uses the **K-Nearest Neighbors (KNN)** algorithm. Rather
than learning a set of explicit rules, KNN compares a new flower's
measurements with examples in the training dataset. It then predicts the
species based on the classes of the nearest examples.

The model uses these four numerical input features:

-   Sepal length
-   Sepal width
-   Petal length
-   Petal width

The classifier predicts one of three iris species: **Iris-setosa**,
**Iris-versicolor**, or **Iris-virginica**.

This project demonstrates a complete introductory machine learning
workflow: loading data, preparing features and labels, splitting the
dataset, training a model, generating predictions, and evaluating
performance.

## Problem Statement

Given the sepal and petal measurements of an iris flower, determine
which of the three iris species it belongs to.

This is a **multi-class classification problem** because the model must
choose one label from three possible classes.

## Project Objectives

-   Understand the fundamentals of supervised machine learning.
-   Use Scikit-learn to implement the K-Nearest Neighbors algorithm.
-   Load and prepare a dataset for classification.
-   Separate input features from target labels.
-   Split the data into training and testing sets.
-   Train a classification model using the training data.
-   Predict labels for unseen testing samples.
-   Evaluate model performance using classification accuracy.

## Dataset

The project uses the classic **Iris Flower Dataset**, which is loaded
directly from Scikit-learn using `load_iris()`.

``` python
from sklearn.datasets import load_iris

iris = load_iris()
```

### Dataset Overview

  Property         Description
  ---------------- ----------------------------
  Dataset          Iris Flower Dataset
  Total samples    150
  Input features   4
  Target classes   3
  Problem type     Multi-class classification
  Data type        Numerical

### Input Features

  Feature        Description
  -------------- ------------------------------
  Sepal length   Length of the flower's sepal
  Sepal width    Width of the flower's sepal
  Petal length   Length of the flower's petal
  Petal width    Width of the flower's petal

### Target Classes

The dataset contains three species:

  Label   Species
  ------- -----------------
  0       Iris-setosa
  1       Iris-versicolor
  2       Iris-virginica

`<AsyncImage query="Iris setosa Iris versicolor Iris virginica three flower species botanical comparison" aspectRatio="16:9" width="100%"/>`{=html}

## Technology Stack

  -----------------------------------------------------------------------
  Technology / Library                Purpose
  ----------------------------------- -----------------------------------
  Python 3.x                          Main programming language

  Scikit-learn                        Dataset loading, model training,
                                      prediction, and evaluation

  `sklearn.datasets`                  Loads the Iris dataset

  `sklearn.model_selection`           Splits data into training and
                                      testing sets

  `sklearn.neighbors`                 Provides the KNN classifier

  `sklearn.metrics`                   Calculates model accuracy
  -----------------------------------------------------------------------

### Machine Learning Concepts

-   Supervised learning
-   K-Nearest Neighbors (KNN)
-   Multi-class classification
-   Training and testing data
-   Distance-based classification
-   Model prediction
-   Performance evaluation

## Project Structure

The project uses a simple structure centered around the main Python
implementation.

``` text
iris-knn-classifier/
│
├── iris_knn.py
├── README.md
└── requirements.txt
```

  -----------------------------------------------------------------------
  File                                Responsibility
  ----------------------------------- -----------------------------------
  `iris_knn.py`                       Main implementation of the KNN
                                      classification workflow

  `README.md`                         Project documentation and setup
                                      instructions

  `requirements.txt`                  Lists the Python dependencies
  -----------------------------------------------------------------------

## Getting Started

Follow these steps to run the project on your local machine.

### Prerequisites

-   Python 3.x
-   pip package manager
-   Git
-   Internet connection to install the dependency

### 1. Clone the Repository

Replace the URL with the actual URL of your GitHub repository.

``` bash
git clone https://github.com/your-username/iris-knn-classifier.git
```

### 2. Navigate to the Project Directory

``` bash
cd iris-knn-classifier
```

### 3. Create a Virtual Environment (Recommended)

``` bash
python -m venv venv
```

Activate it:

**Windows**

``` bash
venv\Scripts\activate
```

**Linux / macOS**

``` bash
source venv/bin/activate
```

### 4. Install Dependencies

Install Scikit-learn:

``` bash
pip install scikit-learn
```

Alternatively, add the following to `requirements.txt`:

``` text
scikit-learn
```

Then install the dependencies:

``` bash
pip install -r requirements.txt
```

## How the Project Works

The application follows a standard supervised machine learning workflow.

### Workflow

``` text
                 Iris Dataset
                      |
                      v
             Separate Features
                 and Labels
                      |
                      v
              Split the Dataset
                      |
             +--------+--------+
             |                 |
             v                 v
        Training Data      Testing Data
             |
             v
       Initialize KNN
          (k = 5)
             |
             v
        Train the Model
             |
             v
      Predict Test Samples
             |
             v
     Compare Actual Labels
       with Predictions
             |
             v
      Calculate Accuracy
```

### Implementation

The following code demonstrates the complete classification workflow
used in the project:

``` python
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# Load the Iris dataset
iris = load_iris()

X = iris.data
y = iris.target

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Initialize the KNN classifier
model = KNeighborsClassifier(n_neighbors=5)

# Train the model
model.fit(X_train, y_train)

# Generate predictions
y_pred = model.predict(X_test)

# Evaluate model accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"KNN Model Accuracy: {accuracy * 100:.2f}%")
```

### Step-by-Step Explanation

**1. Load the dataset**

`load_iris()` loads the Iris dataset. `X` contains the four input
measurements, while `y` contains the corresponding species labels.

**2. Split the dataset**

`train_test_split()` divides the data into two subsets:

-   **80% training data:** Used to fit the model.
-   **20% testing data:** Used to evaluate predictions on data not used
    for training.

**3. Initialize the classifier**

`KNeighborsClassifier(n_neighbors=5)` creates a KNN classifier that
considers the five nearest training samples when making a prediction.

**4. Train the model**

The `fit()` method provides the training features and their labels to
the classifier.

**5. Generate predictions**

The `predict()` method predicts the species labels for the testing
samples.

**6. Evaluate the model**

`accuracy_score()` compares the predicted labels with the actual testing
labels and calculates the proportion of correct predictions.

## KNN Algorithm

K-Nearest Neighbors is a supervised machine learning algorithm used for
classification and regression.

For a classification task, KNN works as follows:

1.  Receive a new data point that needs to be classified.
2.  Calculate its distance from the training data points.
3.  Identify the `k` nearest neighbors.
4.  Check the class labels of those neighbors.
5.  Assign the class with the most votes.

In this project, `k = 5`. Therefore, the classifier considers the five
nearest training samples when predicting a flower's species.

`<AsyncImage query="K nearest neighbors KNN classification educational diagram showing five nearest neighbors and colored classes" aspectRatio="16:9" width="100%"/>`{=html}

## Model Configuration

The classifier uses the following configuration:

  Parameter                   Value
  --------------------------- ----------------------------------
  Algorithm                   K-Nearest Neighbors
  Number of neighbors (`k`)   5
  Distance metric             Euclidean (Scikit-learn default)
  Training split              80%
  Testing split               20%
  Random state                42

The `random_state=42` setting makes the train-test split reproducible
when the same data and Scikit-learn setup are used.

## Results and Evaluation

`<box border radius="lg" padding={3} gap={2}>`{=html}
`<text color="secondary" weight="medium" size="sm">`{=html}Reported
test-set accuracy`</text>`{=html}
```{=html}
<title size="2xl" color="success" tabularNums>
```
80.00%
```{=html}
</title>
```
`<text color="secondary" size="xs">`{=html}Based on the 80/20 train-test
split with random_state=42.`</text>`{=html} `</box>`{=html}

The KNN classifier achieved **80% accuracy** on the selected testing
dataset.

### Evaluation Summary

  Metric                    Result
  ----------------------- --------
  Total dataset samples        150
  Training samples             120
  Testing samples               30
  Correct predictions           24
  Incorrect predictions          6
  Model accuracy            80.00%

The result shows how KNN uses the distances between flower measurements
to classify observations into species.

**Important:** This accuracy represents one particular train-test split.
It does not guarantee the same performance on every split or on new
real-world data.

## Future Improvements

The project can be extended in several ways:

-   **Hyperparameter tuning:** Test different values of `k` to find a
    suitable number of neighbors.
-   **Cross-validation:** Use k-fold cross-validation to get a more
    reliable estimate of model performance.
-   **Confusion matrix:** Examine correct and incorrect predictions for
    each flower species.
-   **Additional evaluation metrics:** Calculate precision, recall, and
    F1-score alongside accuracy.
-   **Data visualization:** Visualize feature distributions and
    classification results using Matplotlib or Seaborn.
-   **Feature scaling:** Apply standardization or normalization and
    compare its effect on distance-based predictions.
-   **Model comparison:** Compare KNN with Support Vector Machine (SVM),
    Decision Tree, and Logistic Regression classifiers.

## Learning Outcomes

Through this project, I gained practical experience in:

-   Understanding supervised machine learning.
-   Loading built-in datasets using Scikit-learn.
-   Preparing numerical data for classification.
-   Splitting data into training and testing sets.
-   Implementing the K-Nearest Neighbors algorithm.
-   Understanding distance-based classification.
-   Training a machine learning classifier.
-   Generating predictions for unseen samples.
-   Evaluating classification performance using accuracy.

## License

This project is available for educational and learning purposes.

------------------------------------------------------------------------

::: {align="center"}
**Developed as part of my internship and machine learning learning
journey.**

*Building practical machine learning projects and strengthening core
concepts.*
:::
