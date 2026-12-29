# 🌸 Iris Flower Classification Using K-Nearest Neighbors (KNN)

### Supervised Machine Learning | Multi-Class Classification

A beginner-friendly machine learning project that predicts the species of an iris flower using the **K-Nearest Neighbors (KNN)** algorithm and **Scikit-learn**.

The classifier uses four numerical measurements — sepal length, sepal width, petal length, and petal width — to predict one of three iris species: *Iris-setosa*, *Iris-versicolor*, or *Iris-virginica*.

This project demonstrates a basic supervised machine learning workflow, from loading and splitting a dataset to training a classifier, making predictions, and evaluating accuracy.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Scikit--learn-Machine_Learning-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/Algorithm-KNN-7952B3?style=for-the-badge" alt="KNN">
  <img src="https://img.shields.io/badge/Task-Multi--Class_Classification-0D6EFD?style=for-the-badge" alt="Multi-class classification">
  <img src="https://img.shields.io/badge/Status-Completed-198754?style=for-the-badge" alt="Completed">
</p>

<p align="center">
  <strong>Internship Project • Machine Learning • Supervised Learning</strong>
</p>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Problem Statement](#-problem-statement)
- [Project Objectives](#-project-objectives)
- [Dataset](#-dataset)
- [Technology Stack](#️-technology-stack)
- [Project Structure](#-project-structure)
- [Installation and Setup](#️-installation-and-setup)
- [Machine Learning Workflow](#-machine-learning-workflow)
- [Understanding KNN](#-understanding-the-knn-algorithm)
- [Model Configuration](#️-model-configuration)
- [Results and Evaluation](#-results-and-evaluation)
- [Advantages and Limitations](#️-advantages-and-limitations)
- [Future Improvements](#-future-improvements)
- [Learning Outcomes](#-learning-outcomes)
- [Project Information](#-project-information)

---

## 📌 Overview

**Iris Flower Classification** is a supervised machine learning project that predicts the species of an iris flower from its physical measurements.

The project uses the **K-Nearest Neighbors (KNN)** algorithm. When a new flower sample is provided, KNN finds the closest samples in the training dataset and predicts the class that receives the most votes among those neighbors.

### Input Features

The classifier uses four measurements:

1. Sepal length
2. Sepal width
3. Petal length
4. Petal width

### Target Classes

The model predicts one of the following species:

- Iris-setosa
- Iris-versicolor
- Iris-virginica

### Key Features

- Loads the Iris dataset directly from Scikit-learn.
- Separates numerical features from target labels.
- Splits the data into training and testing sets.
- Implements a KNN classifier with five neighbors.
- Predicts the species of test samples.
- Evaluates predictions using classification accuracy.

### Project Summary

| Component | Details |
|---|---|
| Programming Language | Python 3.x |
| Machine Learning Library | Scikit-learn |
| Algorithm | K-Nearest Neighbors (KNN) |
| Learning Type | Supervised Learning |
| Problem Type | Multi-class Classification |
| Dataset | Iris Flower Dataset |
| Total Samples | 150 |
| Input Features | 4 |
| Target Classes | 3 |
| Training Split | 80% |
| Testing Split | 20% |
| Number of Neighbors (`K`) | 5 |

---

## 🎯 Problem Statement

Identifying an iris flower species requires examining its physical characteristics. This project uses machine learning to automate that classification.

The model receives four numerical measurements — sepal length, sepal width, petal length, and petal width — and compares them with labeled examples in the Iris dataset. It then predicts the most likely species.

Because the model chooses one class from three possible species, this is a **multi-class classification problem**.

### Input and Output

| Input Feature | Description |
|---|---|
| Sepal Length | Length of the flower's sepal |
| Sepal Width | Width of the flower's sepal |
| Petal Length | Length of the flower's petal |
| Petal Width | Width of the flower's petal |

**Expected output:** The predicted iris flower species.

---

## 🚀 Project Objectives

- Understand the basics of supervised machine learning.
- Explore the Iris Flower Dataset.
- Implement KNN using Scikit-learn.
- Understand input features and target labels.
- Divide data into training and testing sets.
- Train a classifier using labeled data.
- Generate predictions for unseen samples.
- Evaluate model performance using accuracy.
- Understand how distance-based classification works.

---

## 🌼 Dataset

This project uses the classic **Iris Flower Dataset**, available through Scikit-learn's built-in datasets module.

The dataset contains 150 samples. Each sample has four numerical measurements and a label identifying its iris species.

### Load the Dataset

```python
from sklearn.datasets import load_iris

iris = load_iris()
```

### Dataset Information

| Property | Description |
|---|---|
| Dataset Name | Iris Flower Dataset |
| Total Samples | 150 |
| Input Features | 4 |
| Target Classes | 3 |
| Data Type | Numerical |
| Problem Type | Multi-class Classification |
| Dataset Access | Scikit-learn |

### Target Labels

| Label | Species |
|---:|---|
| 0 | Iris-setosa |
| 1 | Iris-versicolor |
| 2 | Iris-virginica |

---

## 🛠️ Technology Stack

### Technologies and Libraries

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="Scikit-learn">
</p>

| Technology / Module | Purpose |
|---|---|
| Python 3.x | Main programming language |
| Scikit-learn | Machine learning library |
| `sklearn.datasets` | Loads the Iris dataset |
| `sklearn.model_selection` | Splits the dataset into training and testing sets |
| `sklearn.neighbors` | Provides the KNN classifier |
| `sklearn.metrics` | Evaluates classification performance |

### Machine Learning Concepts

- Supervised Learning
- K-Nearest Neighbors (KNN)
- Multi-class Classification
- Features and Target Labels
- Training and Testing Data
- Distance-Based Classification
- Model Fitting and Prediction
- Performance Evaluation

---

## 📂 Project Structure

The project uses a simple structure:

```text
iris-knn-classifier/
│
├── iris_knn.py
├── requirements.txt
└── README.md
```

### File Descriptions

| File | Description |
|---|---|
| `iris_knn.py` | Contains dataset loading, data splitting, model training, prediction, and evaluation. |
| `requirements.txt` | Lists the Python dependency required by the project. |
| `README.md` | Project documentation and setup instructions. |

---

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### Prerequisites

- Python 3.x
- pip package manager
- Git (if cloning the repository)
- Visual Studio Code or another code editor

### 1. Clone the Repository

Replace the example URL with your actual GitHub repository URL.

```bash
git clone https://github.com/your-username/iris-knn-classifier.git
```

### 2. Open the Project Directory

```bash
cd iris-knn-classifier
```

### 3. Create a Virtual Environment

A virtual environment keeps this project's dependencies separate from other Python projects.

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

On Linux or macOS:

```bash
source venv/bin/activate
```

### 4. Install the Dependency

Create a `requirements.txt` file with:

```text
scikit-learn
```

Then install it:

```bash
pip install -r requirements.txt
```

Alternatively, install Scikit-learn directly:

```bash
pip install scikit-learn
```

### 5. Run the Project

```bash
python iris_knn.py
```

The script loads the dataset, prepares the data, trains the classifier, predicts the test samples, and prints the accuracy.

---

## 🔄 Machine Learning Workflow

The project follows a standard supervised machine learning pipeline:

```text
                  IRIS DATASET
                       |
                       v
                  LOAD DATASET
                       |
                       v
             SEPARATE FEATURES
                 AND LABELS
                       |
                       v
                TRAIN-TEST SPLIT
                       |
              +--------+--------+
              |                 |
              v                 v
        TRAINING DATA       TESTING DATA
              |
              v
        INITIALIZE KNN
            (K = 5)
              |
              v
          FIT MODEL
              |
              v
       PREDICT TEST DATA
              |
              v
      COMPARE PREDICTIONS
          WITH ACTUAL
              |
              v
       CALCULATE ACCURACY
              |
              v
         MODEL EVALUATION
```

### Complete Implementation

The following example shows the main workflow described in this README:

```python
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# Load the Iris dataset
iris = load_iris()

# Separate input features and target labels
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

# Train the classifier
model.fit(X_train, y_train)

# Generate predictions for the testing data
y_pred = model.predict(X_test)

# Calculate classification accuracy
accuracy = accuracy_score(y_test, y_pred)

# Display the result
print(f"KNN Model Accuracy: {accuracy * 100:.2f}%")
```

### Step-by-Step Explanation

**1. Load the dataset**

```python
iris = load_iris()
```

Loads the Iris dataset from Scikit-learn.

**2. Separate features and labels**

```python
X = iris.data
y = iris.target
```

- `X` contains the four flower measurements.
- `y` contains the corresponding species labels.

**3. Split the dataset**

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

The dataset is divided into:

- **80% training data:** Used to fit the classifier.
- **20% testing data:** Used to evaluate predictions.

The `random_state=42` setting makes the random split reproducible.

**4. Initialize the KNN classifier**

```python
model = KNeighborsClassifier(n_neighbors=5)
```

Creates a classifier that considers the five nearest training samples when predicting a class.

**5. Train the classifier**

```python
model.fit(X_train, y_train)
```

Provides the training samples and their known labels to the classifier. KNN is often described as a *lazy learning* algorithm because it stores the training data rather than learning a traditional set of model coefficients during fitting.

**6. Generate predictions**

```python
y_pred = model.predict(X_test)
```

Predicts a species label for each testing sample.

**7. Evaluate the predictions**

```python
accuracy = accuracy_score(y_test, y_pred)
```

Compares the predicted labels with the actual labels and calculates the proportion of correct predictions.

---

## 🧠 Understanding the KNN Algorithm

**K-Nearest Neighbors (KNN)** is a supervised machine learning algorithm used for classification and regression.

For classification, it predicts the class of a new data point by finding the closest training samples and selecting the class that receives the most votes.

### How KNN Works

1. Receive a new data point that needs classification.
2. Calculate its distance from the training data points.
3. Identify the `K` nearest neighbors.
4. Check the class labels of those neighbors.
5. Predict the class with the most votes.

### Example: K = 5

Suppose the five nearest neighbors have these species labels:

| Neighbor | Species |
|---|---|
| Neighbor 1 | Iris-setosa |
| Neighbor 2 | Iris-versicolor |
| Neighbor 3 | Iris-setosa |
| Neighbor 4 | Iris-setosa |
| Neighbor 5 | Iris-virginica |

In this example, **Iris-setosa** receives three out of five votes, so it is the predicted class.

### Euclidean Distance

KNN commonly uses Euclidean distance to measure the distance between two data points.

\[
d(x,y)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}
\]

Where:

- \(x\) represents the first data point.
- \(y\) represents the second data point.
- \(n\) represents the number of features.
- \(d\) represents the calculated distance.

In this project, Scikit-learn's default Minkowski distance with `p=2` is equivalent to Euclidean distance.

---

## ⚙️ Model Configuration

The classifier uses the following settings:

| Parameter | Value |
|---|---|
| Algorithm | K-Nearest Neighbors |
| Number of Neighbors (`K`) | 5 |
| Distance Metric | Euclidean (Minkowski with `p=2`) |
| Training Split | 80% |
| Testing Split | 20% |
| Random State | 42 |
| Evaluation Metric | Accuracy |

### Why K = 5?

The value of `K` determines how many nearby training samples are considered when making a prediction.

This project sets `K` to 5. The classifier checks the five nearest samples and predicts the species that receives the most votes.

- **Smaller K:** Predictions can be more sensitive to individual nearby samples.
- **Larger K:** More neighbors contribute to the prediction, which can make the decision less sensitive to individual samples.

The best value of `K` can depend on the dataset and should be tested rather than assumed.

---

## 📊 Results and Evaluation

The project evaluates the classifier using **classification accuracy**.

Accuracy measures the proportion of testing samples that the model classified correctly.

### Accuracy Formula

\[
Accuracy = \frac{Correct\ Predictions}{Total\ Predictions}\times 100
\]

### Evaluation Code

```python
accuracy = accuracy_score(y_test, y_pred)
print(f"KNN Model Accuracy: {accuracy * 100:.2f}%")
```

### Dataset Split

| Metric | Value |
|---|---:|
| Total Dataset Samples | 150 |
| Training Samples | 120 |
| Testing Samples | 30 |
| Evaluation Metric | Accuracy |
| Classification Algorithm | KNN |

### Understanding the Accuracy

For example, if the classifier correctly predicts 27 out of 30 test samples:

\[
Accuracy = \frac{27}{30}\times100 = 90\%
\]

This is only an example to explain the calculation. It is **not a reported result** for this project. Run `iris_knn.py` to see the actual accuracy produced by the implementation.

---

## ⚖️ Advantages and Limitations

### Advantages

- Easy to understand and implement.
- Can be used for classification problems.
- Has a simple fitting process.
- Supports multiple classification categories.
- Makes predictions using nearby training samples.

### Limitations

- Prediction can become slower as the dataset grows.
- Distance calculations can become expensive when there are many features.
- Irrelevant features can affect the calculated distances.
- The choice of `K` can influence the predictions.
- Features with different scales can affect distance-based results, so feature scaling may be useful.

---

## 🔮 Future Improvements

The project can be extended with additional experiments and evaluation methods:

- [ ] **Hyperparameter Tuning:** Test different values of `K`.
- [ ] **Cross-Validation:** Use k-fold cross-validation for a more reliable estimate of model performance.
- [ ] **Confusion Matrix:** Examine correct and incorrect predictions for each species.
- [ ] **Additional Metrics:** Calculate precision, recall, and F1-score.
- [ ] **Data Visualization:** Visualize feature distributions and classification results.
- [ ] **Feature Scaling:** Apply standardization or normalization and compare the results.
- [ ] **Model Comparison:** Compare KNN with Decision Tree, Support Vector Machine, and Logistic Regression.
- [ ] **Interactive Prediction:** Build an interface where users can enter flower measurements and receive a prediction.

---

## 📚 Learning Outcomes

Through this project, I gained practical experience in:

- Understanding supervised machine learning.
- Loading and exploring datasets with Scikit-learn.
- Working with numerical input features.
- Separating features and target labels.
- Preparing training and testing datasets.
- Implementing the K-Nearest Neighbors algorithm.
- Understanding distance-based classification.
- Fitting a machine learning classifier.
- Generating predictions for unseen samples.
- Evaluating classification performance using accuracy.
- Following a basic machine learning workflow.

---

## 📄 Project Information

| Detail | Information |
|---|---|
| Project Name | Iris Flower Classification |
| Algorithm | K-Nearest Neighbors (KNN) |
| Domain | Machine Learning |
| Project Type | Internship Project |
| Learning Type | Supervised Learning |
| Problem Type | Multi-class Classification |
| Dataset | Iris Flower Dataset |
| Main Library | Scikit-learn |
| Programming Language | Python |
| Status | Completed |

---

<p align="center">
  <strong>Internship Project • Machine Learning • Supervised Classification</strong>
</p>

<p align="center">
  <em>Learning Machine Learning Through Practical Implementation. 🌸</em>
</p>

<p align="center">
  ⭐ If you find this project interesting, consider giving the repository a star!
</p>
