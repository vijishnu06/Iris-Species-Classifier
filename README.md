# Iris Species Classifier

A supervised machine learning project that trains a Decision Tree Classifier on the classic Iris dataset to classify iris flower species from their measurements.

## Overview

This notebook walks through a complete, beginner-friendly ML workflow: loading and exploring data, cleaning and visualizing it, training a Decision Tree classifier, evaluating its performance, and using the trained model to predict the species of a new sample.

## Dataset

**Iris Dataset** — a classic multi-class classification dataset (loaded directly from `sklearn.datasets`, no download required).

- **150 samples** across **3 species**: *Iris Setosa*, *Iris Versicolor*, *Iris Virginica*
- **4 features** per sample (all in cm): Sepal Length, Sepal Width, Petal Length, Petal Width
- Perfectly balanced: 50 samples per class

## Algorithm

**Decision Tree Classifier** (`sklearn.tree.DecisionTreeClassifier`)
- Criterion: Gini impurity
- Max depth: 4 (to keep the tree interpretable and prevent overfitting)
- Train/test split: 80% / 20%, stratified, `random_state=42` for reproducibility

## Tech Stack

- Python 3
- `numpy`, `pandas` — data handling
- `matplotlib`, `seaborn` — visualization
- `scikit-learn` — model building and evaluation
- Google Colab (or any Jupyter environment)

## Notebook Structure

| Step | Description |
|---|---|
| **1** | Import required libraries |
| **2** | Load the Iris dataset |
| **3** | Data exploration and cleaning (stats, missing values, class distribution, pairplot, correlation heatmap) |
| **4** | Prepare data for training (train/test split) |
| **5** | Build the Decision Tree model |
| **6** | Model evaluation (accuracy, confusion matrix, classification report, feature importance) |
| **7** | Interpretation of results and insights |
| — | Predict the species of a new, unseen sample |

## Getting Started

### Run in Google Colab (recommended)

1. Open `AI_Assignment_Q3_ML_Model.ipynb` in Google Colab.
2. Run all cells in order — no dataset download or API keys needed, everything runs self-contained via `sklearn`.

### Run locally

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook AI_Assignment_Q3_ML_Model.ipynb
```

## Key Results

- **No missing values**; dataset is perfectly balanced across classes.
- **Petal length and petal width** are the most discriminating features, and are highly correlated with each other (r ≈ 0.96).
- The tree's first split is on petal length (≤ 2.45 cm), which perfectly isolates *Setosa* from the other two species.
- *Iris Setosa* is classified with 100% precision and recall (linearly separable from the other classes).
- The model achieves high test accuracy with training/testing accuracy close together, indicating **no significant overfitting**.

## Example Prediction

Given a new flower measurement (Sepal L=5.9cm, Sepal W=3.0cm, Petal L=4.8cm, Petal W=1.8cm), the trained model predicts the species along with class probabilities.

## License

This project is provided for educational purposes as part of an AI/ML assignment.
