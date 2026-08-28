# Internship-day1-machinelearning
Iris Flower Classification using K-Nearest Neighbors (KNN)
📌 Overview

This project is part of my internship. It implements a K-Nearest Neighbors (KNN) classifier using Scikit-learn to predict the species of an iris flower based on its physical measurements, using the built-in Iris dataset.

📂 Dataset

Loaded directly from sklearn.datasets.load_iris() — no external file needed. It contains 150 samples with 4 features each:

Sepal Length (cm)
Sepal Width (cm)
Petal Length (cm)
Petal Width (cm)

Target labels (species):

0 → Iris-setosa
1 → Iris-versicolor
2 → Iris-virginica
🛠️ Technologies Used
Python 3.x
Scikit-learn (sklearn)
⚙️ Installation
bash
pip install scikit-learn
🚀 Usage

Run the script:

bash
python iris_knn.py
🧠 Code Walkthrough
Import libraries — load_iris, train_test_split, KNeighborsClassifier, accuracy_score.
Load data — Features (X) and target labels (y) from the built-in Iris dataset.
Split data — 80% training / 20% testing, using random_state=42 for reproducibility.
Train model — KNeighborsClassifier(n_neighbors=5) trained on X_train, y_train.
Predict — Model predicts species for X_test.
Evaluate — accuracy_score compares predictions (y_pred) to true labels (y_test).
python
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
⚙️ Model Configuration
Parameter	Value
Algorithm	K-Nearest Neighbors
K (neighbors)	5
Distance metric	Euclidean (default)
Train/Test split	80% / 20%
Random state	42
✅ Result
KNN Model Accuracy: 100.00%

The model correctly classified all 30 samples in the test set. This isn't unusual for the Iris dataset — its classes are cleanly separated by petal measurements, so simple models like KNN often achieve perfect or near-perfect accuracy. (Accuracy is always between 0% and 100%, since it's the fraction of correct predictions.)

🔮 Future Improvements
Test different values of k and plot accuracy vs. k.
Use cross-validation instead of a single train/test split for a more robust estimate.
Add a confusion matrix to see per-class performance.
Compare against other classifiers (SVM, Decision Tree, Logistic Regression).
🙋 Author

Your Name Internship Project — Machine Learning (Add your internship organization / mentor name here)
