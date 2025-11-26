
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris, load_wine
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score
)


def evaluate_model(model, X_train, X_test, y_train, y_test):
    """Train, predict and compute evaluation metrics."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    cm = confusion_matrix(y_test, y_pred)
    
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average='weighted'),
        "Recall": recall_score(y_test, y_pred, average='weighted'),
        "F1-score": f1_score(y_test, y_pred, average='weighted'),
        "Confusion Matrix": cm
    }
    return metrics


def cross_val_metrics(model, X, y):
    """Compute 5-fold cross validation metrics."""
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    accuracy = cross_val_score(model, X, y, cv=kf, scoring='accuracy').mean()
    precision = cross_val_score(model, X, y, cv=kf, scoring='precision_weighted').mean()
    recall = cross_val_score(model, X, y, cv=kf, scoring='recall_weighted').mean()
    f1 = cross_val_score(model, X, y, cv=kf, scoring='f1_weighted').mean()
    
    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    }



def run_experiment(name, dataset):
    print(f"\n========== DATASET: {name} ==========\n")
    
    X = dataset.data
    y = dataset.target
    
    # Preprocessing
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    # Train-test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    models = {
        "Naive Bayes": GaussianNB(),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(),
        "Logistic Regression": LogisticRegression(max_iter=1000)
    }
    
    results_random = {}
    results_cv = {}
    
    for model_name, model in models.items():
        print(f"\n--- Model: {model_name} ---")
        
        # Random Sampling Evaluation
        res = evaluate_model(model, X_train, X_test, y_train, y_test)
        results_random[model_name] = res
        
        print("Confusion Matrix:")
        print(res["Confusion Matrix"])
        print("Accuracy:", res["Accuracy"])
        print("Precision:", res["Precision"])
        print("Recall:", res["Recall"])
        print("F1-score:", res["F1-score"])
        
        # 5-fold Cross Validation
        cv_res = cross_val_metrics(model, X, y)
        results_cv[model_name] = cv_res
    
    return results_random, results_cv




def plot_metrics(results_random, results_cv, dataset_name):

    metrics = ["Accuracy", "Precision", "Recall", "F1-score"]
    model_names = list(results_random.keys())
    
    for metric in metrics:
        plt.figure(figsize=(10,5))
        
        r_vals = [results_random[m][metric] for m in model_names]
        cv_vals = [results_cv[m][metric] for m in model_names]
        
        x = np.arange(len(model_names))
        width = 0.35
        
        plt.bar(x - width/2, r_vals, width, label='80/20 Random Split')
        plt.bar(x + width/2, cv_vals, width, label='5-fold CV')
        
        plt.xticks(x, model_names)
        plt.ylabel(metric)
        plt.title(f"{metric} Comparison – {dataset_name}")
        plt.legend()
        plt.show()



iris = load_iris()
wine = load_wine()

# Iris Results
iris_random, iris_cv = run_experiment("Iris", iris)
plot_metrics(iris_random, iris_cv, "Iris Dataset")

# Wine Results
wine_random, wine_cv = run_experiment("Wine", wine)
plot_metrics(wine_random, wine_cv, "Wine Dataset")
