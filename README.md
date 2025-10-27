# PR-HW1 - Machine Learning Classifiers with Visualization

A comprehensive machine learning framework featuring three classifiers with built-in evaluation visualizations.

> **Quick Start**: See [GETTING_STARTED.md](GETTING_STARTED.md) for 2-minute setup guide!

## Features

✨ **Three Powerful Classifiers:**
- **MLP (Multi-Layer Perceptron)** - Neural network for complex patterns
- **KNN (K-Nearest Neighbors)** - Instance-based learning
- **SVM (Support Vector Machine)** - State-of-the-art ensemble method

📊 **Rich Visualizations:**
- Confusion matrices with heatmap visualization
- ROC curves with AUC scores for each class
- Toggle visualizations on/off

🚀 **Easy to Use:**
- Simple, consistent API across all classifiers
- Automatic data preprocessing and scaling
- Built-in train/test splitting
- Cross-validation support

## Installation

```bash
# Install dependencies using uv (recommended)
uv sync

# Or using pip
pip install -r requirements.txt
```

## Quick Start

### Command Line Interface (Recommended)

```bash
# Train SVM on iris dataset (default)
./run.sh --data iris.csv

# Train MLP
./run.sh --data iris.csv --model mlp --epochs 80

# Train KNN~
./run.sh --data iris.csv --model knn --neighbors 5

# Compare all models
./run.sh --data iris.csv --model all

# Quick test without visualizations
./run.sh --data iris.csv --model all --no-plots

# 5-fold cross-validation
./run.sh --data iris.csv --model mlp --cross_val_folds 5
```

### Python API

```python
from PR.train import SVMTrainer

# Create trainer
trainer = SVMTrainer("data/iris.csv")

# Train the model
trainer.train()

# Evaluate with visualizations
trainer.eval(show_plots=True)
```

### Common Usage Patterns

```bash
# Quick test without visualizations (faster)
./run.sh --data iris.csv --model knn --no-plots

# Train with custom parameters
./run.sh --data Pulsar.csv --model svm --svm_c 1.0 --svm_kernel rbf

# Get feature importance
./run.sh --data iris.csv --model svm --feature_importance

# Use different train/test split
./run.sh --data iris.csv --model mlp --test_size 0.3 --seed 123

# See all options
./run.sh --help
```

## Available Classifiers

### 1. MLP (Neural Network)

```python
from PR.train import MLPTrainer

trainer = MLPTrainer("data/iris.csv", max_iter=200, lr=1e-3)
trainer.train()
trainer.eval()
```

### 2. KNN (K-Nearest Neighbors)

```python
from PR.train import KNNTrainer

trainer = KNNTrainer("data/iris.csv", n_neighbors=5, weights='uniform')
trainer.train()
trainer.eval()
```

### 3. SVM (Support Vector Machine)

```python
from PR.train import SVMTrainer

trainer = SVMTrainer("data/iris.csv", C=1.0, kernel='rbf')
trainer.train()
trainer.eval()
```

## Visualization Features

All classifiers provide:
- **Confusion Matrix**: Shows true vs predicted labels with heatmap (all datasets)
- **ROC Curve**: Binary classification only (2-class datasets)

**Note**: ROC curves are only displayed for binary classification datasets. For multiclass datasets (3+ classes), only the confusion matrix is shown.

Control visualizations:
```python
trainer.eval(show_plots=True)   # Show plots (default)
trainer.eval(show_plots=False)  # Disable plots
```

## Project Structure

```
PR-HW1/
├── data/
│   ├── iris.csv
│   └── Pulsar.csv
├── PR/
│   ├── __init__.py
│   ├── dataset.py
│   └── train.py
├── .gitignore
├── main.py
├── README.md
├── requirements.txt
└── run.sh
```

## Dependencies

- Python >= 3.8
- scikit-learn
- matplotlib
- seaborn
- pandas

## License

[Add your license here]

## Contributing

[Add contribution guidelines here]

## Contact

[Add contact information here]
