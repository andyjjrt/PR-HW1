# PR-HW1 - Machine Learning Classifiers with Visualization

A comprehensive machine learning framework featuring three classifiers with built-in evaluation visualizations.

> **Quick Start**: See [GETTING_STARTED.md](GETTING_STARTED.md) for 2-minute setup guide!

## Features

✨ **Three Powerful Classifiers:**
- **MLP (Multi-Layer Perceptron)** - Neural network for complex patterns
- **KNN (K-Nearest Neighbors)** - Instance-based learning
- **XGBoost (Gradient Boosting)** - State-of-the-art ensemble method

📊 **Rich Visualizations:**
- Confusion matrices with heatmap visualization
- ROC curves with AUC scores for each class
- Toggle visualizations on/off

🚀 **Easy to Use:**
- Simple, consistent API across all classifiers
- Automatic data preprocessing and scaling
- Built-in train/test splitting

## Installation

```bash
# Install dependencies using uv (recommended)
uv sync

# Or using pip
pip install -e .
```

## Quick Start

### Command Line Interface (Recommended)

```bash
# Train XGBoost on iris dataset (default)
./run.sh --data iris.csv

# Train MLP
./run.sh --data iris.csv --model mlp --epochs 80

# Train KNN
./run.sh --data iris.csv --model knn --neighbors 5

# Compare all models
./run.sh --data iris.csv --model all

# Quick test without visualizations
./run.sh --data iris.csv --model all --no-plots
```

### Python API

```python
from PR.train import XGBoostTrainer

# Create trainer
trainer = XGBoostTrainer("iris.csv")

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
./run.sh --data Pulsar.csv --model xgboost --n_estimators 200 --max_depth 8

# Get feature importance
./run.sh --data iris.csv --model xgboost --feature_importance

# Use different train/test split
./run.sh --data iris.csv --model mlp --test_size 0.3 --seed 123

# See all options
./run.sh --help
```

For complete CLI usage guide, see **[MAIN_USAGE.md](MAIN_USAGE.md)**

## Available Classifiers

### 1. MLP (Neural Network)

```python
from PR.train import Trainer

trainer = Trainer("data.csv", batch_size=16, lr=1e-2)
trainer.train(epochs=80)
trainer.eval()
```

### 2. KNN (K-Nearest Neighbors)

```python
from PR.train import KNNTrainer

trainer = KNNTrainer("data.csv", n_neighbors=5, weights='uniform')
trainer.train()
trainer.eval()
```

### 3. XGBoost (Gradient Boosting)

```python
from PR.train import XGBoostTrainer

trainer = XGBoostTrainer("data.csv", n_estimators=100, max_depth=6)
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

## Example Scripts

- `main.py` - Simple XGBoost example
- `compare_models.py` - Compare all models side-by-side
- `main_visualizations.py` - Full visualization demo
- See **[VISUALIZATION_GUIDE.md](VISUALIZATION_GUIDE.md)** for details

## Documentation

- **[GETTING_STARTED.md](GETTING_STARTED.md)** - 2-minute quick start guide
- **[QUICK_REFERENCE.txt](QUICK_REFERENCE.txt)** - One-page cheat sheet
- **[MAIN_USAGE.md](MAIN_USAGE.md)** - Complete CLI reference
- **[VISUALIZATION_GUIDE.md](VISUALIZATION_GUIDE.md)** - Visualization documentation
- **[CHANGES_SUMMARY.md](CHANGES_SUMMARY.md)** - Feature changelog and API reference
- **[IMPLEMENTATION_COMPLETE.md](IMPLEMENTATION_COMPLETE.md)** - Implementation summary

## Project Structure

```
PR-HW1/
├── run.sh                      # Shell wrapper for easy execution
├── main.py                     # Unified CLI entry point
├── compare_models.py           # Model comparison tool
├── test_setup.py               # Installation verification
│
├── PR/                         # Main package
│   ├── model.py               # Model implementations
│   ├── train.py               # Trainer classes
│   └── dataset.py             # Data loading
│
├── Documentation/
│   ├── README.md              # This file
│   ├── GETTING_STARTED.md     # Quick start
│   ├── QUICK_REFERENCE.txt    # Cheat sheet
│   ├── MAIN_USAGE.md          # CLI guide
│   ├── VISUALIZATION_GUIDE.md # Visualization docs
│   └── CHANGES_SUMMARY.md     # Changelog
│
└── Examples/
    ├── main_knn.py            # KNN examples
    ├── main_xgboost.py        # XGBoost examples
    └── main_visualizations.py # Visualization demo
```

## Dependencies

- Python >= 3.13
- torch >= 2.9.0
- scikit-learn >= 1.7.2
- xgboost >= 2.1.0
- matplotlib >= 3.9.0
- seaborn >= 0.13.0
- pandas >= 2.3.3

## License

[Add your license here]

## Contributing

[Add contribution guidelines here]

## Contact

[Add contact information here]
