"""
Iris Flower Classification using K-Nearest Neighbors (KNN)
==========================================================
This script loads the Iris dataset, performs Exploratory Data Analysis (EDA),
splits and scales the data, trains a KNN classifier, and evaluates its performance.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def main():
    # 1. Load Dataset
    data_path = "Iris.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"'{data_path}' not found. Please place Iris.csv in the same directory."
        )

    df = pd.read_csv(data_path)
    print("--- First 5 Rows ---")
    print(df.head(), "
")

    # 2. Exploratory Data Analysis (EDA)
    print("--- Dataset Info ---")
    print(df.info(), "
")

    print("--- Class Distribution ---")
    print(df["Species"].value_counts(), "
")

    print("--- Statistical Summary ---")
    print(df.describe(), "
")

    # Visualize feature relationships
    sns.pairplot(df, hue="Species")
    plt.suptitle("Iris Dataset Pairplot", y=1.02)
    plt.show()

    # 3. Feature Selection & Train-Test Split
    X = df.drop(["Id", "Species"], axis=1, errors="ignore")
    y = df["Species"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 4. Feature Scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 5. Model Training
    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(X_train, y_train)

    # 6. Predictions & Evaluation
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy:.2f}
")

    print("--- Classification Report ---")
    print(classification_report(y_test, y_pred))

    # 7. Confusion Matrix Visualization
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
