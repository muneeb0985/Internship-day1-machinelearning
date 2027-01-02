# 🌸 Iris Flower Classification Using K-Nearest Neighbors (KNN)

### Machine Learning-Based Flower Classification Project

## 📌 Project Overview

This project uses **Machine Learning** to classify Iris flowers into three different species using the **K-Nearest Neighbors (KNN)** algorithm.

The model uses four flower measurements to predict the flower species:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

The project uses the built-in Iris dataset from Scikit-learn. It demonstrates the basic machine learning workflow, including data loading, data splitting, model training, prediction, and evaluation.

## 🎯 Problem Statement

Identifying flower species manually can take time and requires knowledge of their physical features.

The goal of this project is to develop a machine learning model that can automatically identify an Iris flower species based on its measurements.

## 🎯 Project Objectives

- Understand the basic concepts of supervised machine learning.
- Apply the K-Nearest Neighbors algorithm.
- Load and explore a dataset using Python.
- Split data into training and testing sets.
- Train a machine learning classification model.
- Predict flower species using new measurements.
- Evaluate model performance using accuracy.

## 📊 Dataset Information

This project uses the **Iris Flower Dataset**, which contains 150 samples divided into three flower species.

| Flower Species | Number of Samples |
|---|---:|
| Setosa | 50 |
| Versicolor | 50 |
| Virginica | 50 |
| **Total** | **150** |

### Dataset Features

| Feature | Description |
|---|---|
| Sepal Length | Length of the flower's sepal |
| Sepal Width | Width of the flower's sepal |
| Petal Length | Length of the flower's petal |
| Petal Width | Width of the flower's petal |
| Target | Flower species |

## 🛠️ Technologies Used

- **Python** – Main programming language
- **NumPy** – Numerical operations
- **Pandas** – Data handling and analysis
- **Matplotlib** – Data visualization
- **Seaborn** – Data visualization
- **Scikit-learn** – Machine learning model and evaluation
- **Jupyter Notebook** – Development environment

## 📂 Project Structure

```text
Iris-Flower-Classification/
│
├── iris_classification.ipynb
├── README.md
└── requirements.txt
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd Iris-Flower-Classification
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

If you do not have a requirements file, install the libraries directly:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 4. Run Jupyter Notebook

```bash
jupyter notebook
```

Open `iris_classification.ipynb` and run the notebook cells.

## 🔄 Machine Learning Workflow

The project follows these steps:

1. **Load Dataset:** Load the Iris dataset using Scikit-learn.
2. **Explore Data:** Check the dataset features and target classes.
3. **Split Dataset:** Divide the data into training and testing sets.
4. **Create Model:** Initialize the KNN classifier.
5. **Train Model:** Train the model using training data.
6. **Make Predictions:** Predict flower species using testing data.
7. **Evaluate Model:** Calculate the model's accuracy.

## 🧠 Understanding the KNN Algorithm

K-Nearest Neighbors (KNN) is a supervised machine learning algorithm used for classification and regression.

In this project, KNN classifies a flower by comparing its measurements with the measurements of flowers in the training dataset.

### How KNN Works

1. Take the measurements of a new flower.
2. Calculate the distance between the new flower and training samples.
3. Find the nearest K neighbors.
4. Check the species of those neighbors.
5. Predict the species that appears most frequently.

### Model Configuration

```python
KNeighborsClassifier(n_neighbors=5)
```

Here, `n_neighbors=5` means the model checks the five nearest flowers before making a prediction.

## 📈 Model Training and Evaluation

The dataset is divided into two parts:

| Dataset | Percentage | Samples |
|---|---:|---:|
| Training Data | 80% | 120 |
| Testing Data | 20% | 30 |
| **Total** | **100%** | **150** |

The model is evaluated using classification accuracy.

### Accuracy Formula

\[
Accuracy = \frac{Correct\ Predictions}{Total\ Predictions} \times 100
\]

The actual accuracy should be taken from the results produced by your notebook.

## 💻 Example Python Implementation

```python
# Import required libraries

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Load Iris dataset

iris = load_iris()

X = iris.data
y = iris.target

# Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Create KNN model

model = KNeighborsClassifier(n_neighbors=5)

# Train model

model.fit(X_train, y_train)

# Make predictions

y_pred = model.predict(X_test)

# Calculate accuracy

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

# Predict a new flower

new_flower = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(new_flower)

print("Predicted Flower:", iris.target_names[prediction[0]])
```

## ✅ Advantages of This Project

- Easy to understand and implement.
- Demonstrates supervised machine learning.
- Uses a well-known classification dataset.
- Helps understand how KNN makes predictions.
- Provides practical experience with Scikit-learn.

## ⚠️ Limitations

- KNN can become slower with larger datasets.
- The choice of K can affect prediction results.
- Feature scaling can affect distance-based predictions.
- The model's performance depends on the quality of the data.

## 🚀 Future Improvements

- Test different K values to find a suitable value.
- Apply feature scaling using StandardScaler.
- Add a confusion matrix.
- Generate a classification report.
- Visualize decision boundaries.
- Build a simple web application for flower prediction.

## 📚 Learning Outcomes

Through this project, I learned:

- Basic concepts of machine learning.
- How classification algorithms work.
- How to load and explore datasets.
- How to split data into training and testing sets.
- How to train a KNN classification model.
- How to make predictions.
- How to evaluate a machine learning model.

## 👨‍💻 Author

**Your Name**

Machine Learning Enthusiast | Software Engineering Student

## ⭐ Support

If you find this project useful, consider giving the repository a star ⭐ on GitHub.

---

**Note:** Replace `YOUR_REPOSITORY_URL` and `Your Name` with your actual information. Make sure the project structure and code match your actual repository before publishing.
