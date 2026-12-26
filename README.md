# 🌸 Iris Flower Classification Using K-Nearest Neighbors (KNN)

### Supervised Machine Learning | Multi-Class Classification

A machine learning project that predicts the species of iris flowers using the **K-Nearest Neighbors (KNN)** classification algorithm and **Scikit-learn**.

The model analyzes four numerical measurements — sepal length, sepal width, petal length, and petal width — to classify flowers into three different species.

This project demonstrates the complete basic machine learning workflow, including dataset exploration, data preparation, model training, prediction, and performance evaluation.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/Algorithm-KNN-7952B3?style=for-the-badge" alt="KNN">
  <img src="https://img.shields.io/badge/Problem-Multi--Class_Classification-0D6EFD?style=for-the-badge" alt="Classification">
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

**Iris Flower Classification** is a supervised machine learning project that identifies the species of an iris flower based on its physical measurements.

The project implements the **K-Nearest Neighbors (KNN)** algorithm. It classifies a new flower by finding the closest samples in the training dataset and selecting the species that receives the majority of votes from its nearest neighbors.

The model uses four input features:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

Using these measurements, the classifier predicts one of the following three iris species:

1. Iris-setosa
2. Iris-versicolor
3. Iris-virginica

The project uses the built-in Iris dataset provided by Scikit-learn.

### Key Features

- Implementation of the K-Nearest Neighbors algorithm.
- Supervised multi-class classification.
- Dataset loading using Scikit-learn.
- Separation of input features and target labels.
- Training and testing dataset preparation.
- Model training and prediction.
- Classification accuracy evaluation.
- Practical implementation of distance-based learning.

### Project Overview

| Component | Details |
|---|---|
| Programming Language | Python |
| Machine Learning Library | Scikit-learn |
| Algorithm | K-Nearest Neighbors |
| Learning Type | Supervised Learning |
| Problem Type | Multi-Class Classification |
| Dataset | Iris Flower Dataset |
| Total Samples | 150 |
| Input Features | 4 |
| Target Classes | 3 |
| Training Split | 80% |
| Testing Split | 20% |
| Number of Neighbors (K) | 5 |

---

## 🎯 Problem Statement

Identifying the species of an iris flower manually can require examining several physical characteristics.

The objective of this project is to develop a machine learning model that automatically predicts the species of an iris flower using four numerical measurements.

The model receives sepal length, sepal width, petal length, and petal width as input. It then compares these measurements with previously labeled flower samples to predict the most likely species.

Since the model predicts one category from three possible species, this task is considered a **multi-class classification problem**.

### Input Features and Expected Output

| Input Feature | Description |
|---|---|
| Sepal Length | Length of the flower's sepal |
| Sepal Width | Width of the flower's sepal |
| Petal Length | Length of the flower's petal |
| Petal Width | Width of the flower's petal |

**Expected Output:** Predicted iris flower species.

---

## 🚀 Project Objectives

The main objectives of this project are:

- Understand the fundamentals of supervised machine learning.
- Explore and understand the Iris Flower Dataset.
- Implement the K-Nearest Neighbors algorithm using Scikit-learn.
- Understand input features and target labels.
- Divide the dataset into training and testing sets.
- Train a classification model using labeled data.
- Generate predictions for unseen samples.
- Evaluate model performance using classification accuracy.
- Understand how distance-based classification works.

---

## 🌼 Dataset

This project uses the classic **Iris Flower Dataset**, which is available directly through the Scikit-learn library.

The dataset contains 150 flower samples. Each sample includes four numerical measurements and a corresponding species label.

### Loading the Dataset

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
| Problem Type | Multi-Class Classification |
| Dataset Source | Scikit-learn |

### Input Features

Each flower is represented using four numerical measurements:

| Feature | Description |
|---|---|
| Sepal Length | Length of the flower's sepal |
| Sepal Width | Width of the flower's sepal |
| Petal Length | Length of the flower's petal |
| Petal Width | Width of the flower's petal |

### Target Classes

The dataset contains three different iris flower species:

| Label | Species |
|---|---|
| 0 | Iris-setosa |
| 1 | Iris-versicolor |
| 2 | Iris-virginica |

---

## 🛠️ Technology Stack

The project uses Python and Scikit-learn to implement the machine learning classification workflow.

### Technologies and Libraries

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="Scikit-learn">
</p>

| Technology / Library | Purpose |
|---|---|
| Python 3.x | Main programming language |
| Scikit-learn | Machine learning implementation |
| `sklearn.datasets` | Loads the Iris dataset |
| `sklearn.model_selection` | Splits the dataset into training and testing sets |
| `sklearn.neighbors` | Provides the KNN classifier |
| `sklearn.metrics` | Evaluates classification performance |

### Machine Learning Concepts

- Supervised Learning
- K-Nearest Neighbors (KNN)
- Multi-Class Classification
- Feature Selection
- Training and Testing Data
- Distance-Based Classification
- Model Fitting
- Prediction
- Performance Evaluation

---

## 📂 Project Structure

The project follows a simple and organized structure:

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
| `iris_knn.py` | Contains dataset preparation, KNN implementation, training, prediction, and evaluation. |
| `requirements.txt` | Contains the required Python dependencies. |
| `README.md` | Provides project documentation and setup instructions. |

---

## ⚙️ Installation and Setup

Follow these steps to run the project on your local machine.

### Prerequisites

Make sure you have installed:

- Python 3.x
- pip package manager
- Git
- Visual Studio Code or another code editor

### 1. Clone the Repository

Replace the URL with your actual GitHub repository URL.

```bash
git clone https://github.com/your-username/iris-knn-classifier.git
```

### 2. Navigate to the Project Directory

```bash
cd iris-knn-classifier
```

### 3. Create a Virtual Environment

A virtual environment keeps project dependencies separate from other Python projects.

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

Create a `requirements.txt` file containing:

```text
scikit-learn
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Alternatively, install Scikit-learn directly:

```bash
pip install scikit-learn
```

### 5. Run the Project

Execute the Python implementation:

```bash
python iris_knn.py
```

The program performs the following operations:

1. Loads the Iris dataset.
2. Separates input features and target labels.
3. Divides the dataset into training and testing sets.
4. Initializes the KNN classifier.
5. Trains the classifier.
6. Generates predictions for testing samples.
7. Calculates and displays classification accuracy.

---

## 🔄 Machine Learning Workflow

The project follows a standard supervised machine learning pipeline.

### Workflow Diagram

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
               +-------+-------+
               |               |
               v               v
         TRAINING DATA     TESTING DATA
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

### Implementation

The following code demonstrates the complete classification workflow:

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

# Generate predictions
y_pred = model.predict(X_test)

# Calculate classification accuracy
accuracy = accuracy_score(y_test, y_pred)

# Display the result
print(f"KNN Model Accuracy: {accuracy * 100:.2f}%")
```

### Step-by-Step Explanation

**1. Load the Dataset**

```python
iris = load_iris()
```

Loads the Iris dataset from Scikit-learn.

**2. Separate Features and Labels**

```python
X = iris.data
y = iris.target
```

- `X` contains the four numerical flower measurements.
- `y` contains the corresponding species labels.

**3. Split the Dataset**

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

Divides the dataset into two parts:

- **80% Training Data:** Used to train the classifier.
- **20% Testing Data:** Used to evaluate the model's predictions.

The `random_state=42` parameter ensures that the same random split can be reproduced when the code is executed again.

**4. Initialize the KNN Classifier**

```python
model = KNeighborsClassifier(n_neighbors=5)
```

Creates a KNN classifier that considers the five nearest neighbors when making predictions.

**5. Train the Model**

```python
model.fit(X_train, y_train)
```

Provides the training samples and their corresponding labels to the classifier.

KNN is a lazy learning algorithm. Instead of learning traditional model coefficients during training, it stores the training samples and uses them during prediction.

**6. Generate Predictions**

```python
y_pred = model.predict(X_test)
```

Predicts the species labels for the testing samples.

**7. Evaluate Model Performance**

```python
accuracy = accuracy_score(y_test, y_pred)
```

Compares the predicted labels with the actual labels and calculates classification accuracy.

---

## 🧠 Understanding the KNN Algorithm

**K-Nearest Neighbors (KNN)** is a supervised machine learning algorithm used for classification and regression problems.

It predicts the class of a new data point by identifying the closest training samples and examining their class labels.

### How KNN Works

The algorithm follows these steps:

1. Receive a new data point that needs classification.
2. Calculate its distance from the training data points.
3. Identify the K nearest neighbors.
4. Examine the class labels of those neighbors.
5. Assign the class with the highest number of votes.

### Example: K = 5

Suppose the five nearest neighbors have the following species:

| Neighbor | Species |
|---|---|
| Neighbor 1 | Iris-setosa |
| Neighbor 2 | Iris-versicolor |
| Neighbor 3 | Iris-setosa |
| Neighbor 4 | Iris-setosa |
| Neighbor 5 | Iris-virginica |

The predicted class is **Iris-setosa** because it receives three out of five votes.

### Euclidean Distance

KNN commonly uses Euclidean distance to calculate the distance between two data points.

The formula is:

$$
d(x,y)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}
$$

Where:

- \(x\) represents the first data point.
- \(y\) represents the second data point.
- \(n\) represents the number of features.
- \(d\) represents the calculated distance.

In this project, Scikit-learn uses Euclidean distance through its default Minkowski distance configuration with `p=2`.

---

## ⚙️ Model Configuration

The KNN classifier uses the following configuration:

| Parameter | Value |
|---|---|
| Algorithm | K-Nearest Neighbors |
| Number of Neighbors (`K`) | 5 |
| Distance Metric | Euclidean |
| Training Split | 80% |
| Testing Split | 20% |
| Random State | 42 |
| Evaluation Metric | Accuracy |

### Why K = 5?

The value of K determines how many nearby training samples are considered when making a prediction.

In this project, K is set to 5.

This means that the classifier examines the five nearest training samples and predicts the species based on their majority vote.

Changing the value of K can affect classification performance.

- **Smaller K:** Predictions become more sensitive to nearby samples.
- **Larger K:** More neighbors are considered when making predictions.

Selecting a suitable K value is important for achieving good classification performance.

---

## 📊 Results and Evaluation

The model's performance is evaluated using **classification accuracy**.

Accuracy measures the percentage of testing samples that were classified correctly.

### Accuracy Formula

$$
Accuracy =
\frac{Correct\ Predictions}{Total\ Predictions}
\times 100
$$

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

### Understanding the Result

The accuracy score represents how many testing samples the model correctly classified.

For example, if the classifier correctly predicts 27 out of 30 samples:

$$
Accuracy = \frac{27}{30}\times100
$$

$$
Accuracy = 90\%
$$

**Note:** The example above only explains the accuracy calculation. The actual model accuracy should be taken from the output generated by running `iris_knn.py`.

---

## ⚖️ Advantages and Limitations

### Advantages

- Easy to understand and implement.
- Suitable for classification problems.
- Does not require a complex training process.
- Can handle multiple classification categories.
- Makes predictions based on nearby training samples.

### Limitations

- Prediction can become slower with larger datasets.
- Distance calculations can become expensive with many features.
- Performance can be affected by irrelevant features.
- The choice of K can influence classification results.
- Different feature scales can affect distance calculations.

---

## 🔮 Future Improvements

The project can be extended by exploring additional machine learning techniques and evaluation methods.

- [ ] **Hyperparameter Tuning:** Experiment with different K values to identify a suitable number of neighbors.
- [ ] **Cross-Validation:** Apply k-fold cross-validation for more reliable evaluation.
- [ ] **Confusion Matrix:** Analyze correct and incorrect predictions for each species.
- [ ] **Additional Evaluation Metrics:** Calculate precision, recall, and F1-score.
- [ ] **Data Visualization:** Visualize feature distributions and classification results using Matplotlib.
- [ ] **Feature Scaling:** Apply standardization or normalization and compare its effect on predictions.
- [ ] **Model Comparison:** Compare KNN with Decision Tree, Support Vector Machine, and Logistic Regression.
- [ ] **Interactive Prediction:** Develop an interface where users can enter flower measurements and receive predictions.

---

## 📚 Learning Outcomes

Through this project, I gained practical experience in:

- Understanding supervised machine learning.
- Loading and exploring datasets using Scikit-learn.
- Working with numerical input features.
- Separating features and target labels.
- Preparing training and testing datasets.
- Implementing the K-Nearest Neighbors algorithm.
- Understanding distance-based classification.
- Training machine learning classifiers.
- Generating predictions for unseen samples.
- Evaluating classification performance using accuracy.
- Understanding the basic machine learning development workflow.

---

## 📄 Project Information

| Detail | Information |
|---|---|
| Project Name | Iris Flower Classification |
| Algorithm | K-Nearest Neighbors (KNN) |
| Domain | Machine Learning |
| Project Type | Internship Project |
| Learning Type | Supervised Learning |
| Problem Type | Multi-Class Classification |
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
