# 🌸 Iris Flower Classification Using K-Nearest Neighbors (KNN)

A supervised machine learning project that classifies iris flowers into three species using the **K-Nearest Neighbors (KNN)** algorithm and Scikit-learn.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn"/>
  <img src="https://img.shields.io/badge/Algorithm-KNN-7952B3?style=for-the-badge" alt="KNN"/>
  <img src="https://img.shields.io/badge/Problem-Multi--Class%20Classification-0D6EFD?style=for-the-badge" alt="Classification"/>
  <img src="https://img.shields.io/badge/Status-Completed-198754?style=for-the-badge" alt="Completed"/>
</p>

<p align="center">
  <strong>Internship Project | Supervised Machine Learning</strong>
</p>

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Problem Statement](#-problem-statement)
- [Project Objectives](#-project-objectives)
- [Dataset](#-dataset)
- [Technology Stack](#-technology-stack)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [How the Project Works](#-how-the-project-works)
- [Understanding the KNN Algorithm](#-understanding-the-knn-algorithm)
- [Model Configuration](#-model-configuration)
- [Results and Evaluation](#-results-and-evaluation)
- [Future Improvements](#-future-improvements)
- [Learning Outcomes](#-learning-outcomes)
- [License](#-license)

---

## 📖 Overview

**Iris Flower Classification** is a supervised machine learning project that predicts the species of an iris flower based on four physical measurements.

The project uses the **K-Nearest Neighbors (KNN)** algorithm, a distance-based classification technique that predicts the class of a new data point by examining its nearest neighbors in the training dataset.

The model uses four numerical input features:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

Based on these measurements, the classifier predicts one of three iris species:

- Iris-setosa
- Iris-versicolor
- Iris-virginica

This project demonstrates a complete introductory machine learning workflow, including dataset loading, feature preparation, train-test splitting, model training, prediction, and performance evaluation.

## 🎯 Problem Statement

Given the sepal and petal measurements of an iris flower, predict which of the three iris species it belongs to.

This is a **multi-class classification problem** because the model must select one class from three possible categories.

## 🚀 Project Objectives

- Understand the fundamentals of supervised machine learning.
- Implement the K-Nearest Neighbors algorithm using Scikit-learn.
- Load and explore a built-in machine learning dataset.
- Separate input features from target labels.
- Split data into training and testing sets.
- Train a classification model using training data.
- Generate predictions for unseen testing samples.
- Evaluate model performance using classification accuracy.

---

## 🌼 Dataset

The project uses the classic **Iris Flower Dataset**, which is loaded directly from Scikit-learn using `load_iris()`.

```python
from sklearn.datasets import load_iris

iris = load_iris()
```

### Dataset Overview

| Property | Description |
|---|---|
| Dataset | Iris Flower Dataset |
| Total Samples | 150 |
| Input Features | 4 |
| Target Classes | 3 |
| Problem Type | Multi-class Classification |
| Data Type | Numerical |
| Source | Scikit-learn |

### Input Features

| Feature | Description |
|---|---|
| Sepal Length | Length of the flower's sepal |
| Sepal Width | Width of the flower's sepal |
| Petal Length | Length of the flower's petal |
| Petal Width | Width of the flower's petal |

### Target Classes

The dataset contains three iris species:

| Label | Species |
|---|---|
| 0 | Iris-setosa |
| 1 | Iris-versicolor |
| 2 | Iris-virginica |

<p align="center">
  <img src="https://upload.wikimedia.org/wikipedia/commons/thumb/a/a7/Irissetosa1.jpg/320px-Irissetosa1.jpg" width="30%" alt="Iris Setosa"/>
  <img src="https://upload.wikimedia.org/wikipedia/commons/thumb/2/27/Blue_Flag%2C_Ottawa.jpg/320px-Blue_Flag%2C_Ottawa.jpg" width="30%" alt="Iris Versicolor"/>
  <img src="https://upload.wikimedia.org/wikipedia/commons/thumb/9/9f/Iris_virginica.jpg/320px-Iris_virginica.jpg" width="30%" alt="Iris Virginica"/>
</p>

---

## 🛠️ Technology Stack

| Technology / Library | Purpose |
|---|---|
| Python 3.x | Main programming language |
| Scikit-learn | Machine learning implementation |
| `sklearn.datasets` | Loads the Iris dataset |
| `sklearn.model_selection` | Splits data into training and testing sets |
| `sklearn.neighbors` | Provides the KNN classifier |
| `sklearn.metrics` | Calculates model accuracy |

### Machine Learning Concepts

- Supervised Learning
- K-Nearest Neighbors (KNN)
- Multi-class Classification
- Training and Testing Data
- Distance-based Classification
- Model Prediction
- Performance Evaluation

---

## 📂 Project Structure

The project uses a simple structure centered around the main Python implementation.

```text
iris-knn-classifier/
│
├── iris_knn.py
├── README.md
└── requirements.txt
```

| File | Responsibility |
|---|---|
| `iris_knn.py` | Main implementation of the KNN classification workflow |
| `README.md` | Project documentation and setup instructions |
| `requirements.txt` | Lists the Python dependencies |

---

## ⚙️ Getting Started

Follow these steps to run the project on your local machine.

### Prerequisites

- Python 3.x
- pip package manager
- Git
- Internet connection to install dependencies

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

Creating a virtual environment is recommended to keep project dependencies separate.

```bash
python -m venv venv
```

Activate the environment:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

Install Scikit-learn:

```bash
pip install scikit-learn
```

Alternatively, add this dependency to `requirements.txt`:

```text
scikit-learn
```

Then install the requirements:

```bash
pip install -r requirements.txt
```

### 5. Run the Project

```bash
python iris_knn.py
```

---

## 🔄 How the Project Works

The application follows a standard supervised machine learning workflow.

### Project Workflow

```text
             Iris Dataset
                  |
                  v
         Separate Features
             and Labels
                  |
                  v
          Split the Dataset
                  |
          +-------+-------+
          |               |
          v               v
     Training Data    Testing Data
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

The following code demonstrates the classification workflow used in the project.

```python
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

**1. Load the Dataset**

`load_iris()` loads the Iris dataset. `X` contains the four input measurements, while `y` contains the corresponding flower species labels.

**2. Split the Dataset**

`train_test_split()` divides the dataset into two parts:

- **80% Training Data:** Used to train the model.
- **20% Testing Data:** Used to evaluate the model on unseen samples.

**3. Initialize the Classifier**

```python
model = KNeighborsClassifier(n_neighbors=5)
```

This creates a KNN classifier that considers the five nearest training samples when making a prediction.

**4. Train the Model**

```python
model.fit(X_train, y_train)
```

The `fit()` method provides the training features and their corresponding labels to the classifier.

**5. Generate Predictions**

```python
y_pred = model.predict(X_test)
```

The `predict()` method predicts the species labels for the testing samples.

**6. Evaluate the Model**

```python
accuracy = accuracy_score(y_test, y_pred)
```

The `accuracy_score()` function compares predicted labels with actual labels and calculates the percentage of correct predictions.

---

## 🧠 Understanding the KNN Algorithm

K-Nearest Neighbors is a supervised machine learning algorithm used for classification and regression.

It works by comparing a new data point with existing training samples and identifying the nearest neighbors.

### How KNN Works

1. Receive a new data point that needs classification.
2. Calculate its distance from the training data points.
3. Identify the `K` nearest neighbors.
4. Check the class labels of those neighbors.
5. Assign the class with the highest number of votes.

### Example

Suppose a new flower needs to be classified and the model uses `K = 5`.

If its five nearest neighbors have the following labels:

| Neighbor | Predicted Class |
|---|---|
| 1 | Iris-setosa |
| 2 | Iris-versicolor |
| 3 | Iris-setosa |
| 4 | Iris-setosa |
| 5 | Iris-virginica |

The predicted class is **Iris-setosa** because it receives the most votes.

### Distance Calculation

KNN commonly uses Euclidean distance to measure the distance between two data points.

The Euclidean distance formula is:

\[
d(x,y)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}
\]

Here:

- `x` represents one data point.
- `y` represents another data point.
- `n` represents the number of features.
- `d` represents the calculated distance.

In this project, the classifier uses Scikit-learn's default Euclidean distance configuration.

---

## ⚙️ Model Configuration

The classifier uses the following configuration:

| Parameter | Value |
|---|---|
| Algorithm | K-Nearest Neighbors |
| Number of Neighbors (`k`) | 5 |
| Distance Metric | Euclidean |
| Training Split | 80% |
| Testing Split | 20% |
| Random State | 42 |

The `random_state=42` setting makes the train-test split reproducible when the same dataset and setup are used.

---

## 📊 Results and Evaluation

<p align="center">
  <img src="https://img.shields.io/badge/Model%20Accuracy-80.00%25-success?style=for-the-badge" alt="80 percent accuracy"/>
</p>

The KNN classifier achieved **80% accuracy** on the selected testing dataset.

### Evaluation Summary

| Metric | Result |
|---|---:|
| Total Dataset Samples | 150 |
| Training Samples | 120 |
| Testing Samples | 30 |
| Correct Predictions | 24 |
| Incorrect Predictions | 6 |
| Model Accuracy | 80.00% |

### Result Interpretation

The result demonstrates how KNN uses distances between flower measurements to classify observations into different species.

The model correctly classified 24 out of 30 testing samples in this particular experiment.

**Note:** This accuracy represents one train-test split. Results may vary with different splits and on new real-world data.

---

## 🔮 Future Improvements

The project can be extended with additional machine learning techniques and evaluation methods.

- [ ] **Hyperparameter Tuning:** Test different values of `K` to find a suitable number of neighbors.
- [ ] **Cross-Validation:** Use k-fold cross-validation for more reliable performance evaluation.
- [ ] **Confusion Matrix:** Examine correct and incorrect predictions for each species.
- [ ] **Additional Metrics:** Calculate precision, recall, and F1-score alongside accuracy.
- [ ] **Data Visualization:** Visualize feature distributions and classification results using Matplotlib.
- [ ] **Feature Scaling:** Apply standardization or normalization and compare its effect on distance-based predictions.
- [ ] **Model Comparison:** Compare KNN with SVM, Decision Tree, and Logistic Regression classifiers.
- [ ] **Interactive Prediction:** Create a simple interface where users can enter flower measurements and receive predictions.

---

## 📚 Learning Outcomes

Through this project, I gained practical experience in:

- Understanding supervised machine learning.
- Loading built-in datasets using Scikit-learn.
- Preparing numerical data for classification.
- Splitting data into training and testing sets.
- Implementing the K-Nearest Neighbors algorithm.
- Understanding distance-based classification.
- Training a machine learning classifier.
- Generating predictions for unseen samples.
- Evaluating model performance using accuracy.

---

## 📄 License

This project is available for educational and learning purposes.

---

<p align="center">
  <strong>Developed as part of my internship and machine learning learning journey.</strong>
  <br/>
  <em>Learning machine learning concepts through practical implementation. 🌸</em>
</p>
