# Getting Started in 2 Minutes ⚡

## Installation (30 seconds)

```bash
cd /home/andyjjrt/codes/PR-HW1
uv sync  # Already done if dependencies are installed
```

## Your First Model (30 seconds)

```bash
# Train SVM on iris dataset
./run.sh --data iris.csv
```

That's it! You'll see:
- Training progress
- Accuracy metrics
- Confusion matrix visualization
- ROC curve with AUC scores

## Try All Models (1 minute)

```bash
# Compare all three classifiers
./run.sh --data iris.csv --model all
```

You'll get a comparison table showing which model performs best!

## Use Your Own Data (30 seconds)

Place your CSV file in the `data` directory.

```bash
# Just replace iris.csv with your CSV file
./run.sh --data your_dataset.csv --model all
```

**Your CSV should have:**
- First column: ID (will be ignored)
- Middle columns: Features (numeric)
- Last column: Class labels

## Quick Tips

### Fast Iteration (No Visualizations)
```bash
./run.sh --data iris.csv --model all --no-plots
```

### Customize Training
```bash
# MLP with 100 epochs
./run.sh --data iris.csv --model mlp --epochs 100

# KNN with 7 neighbors
./run.sh --data iris.csv --model knn -k 7

# SVM with rbf kernel
./run.sh --data iris.csv --model svm --svm_kernel rbf
```

### Get Help
```bash
./run.sh --help
```

## What's Next?

📖 **Read the docs:**
- `QUICK_REFERENCE.txt` - One-page cheat sheet
- `MAIN_USAGE.md` - Complete CLI guide
- `README.md` - Full overview

🔍 **Explore examples:**
```bash
cat QUICK_REFERENCE.txt      # Quick reference
cat MAIN_USAGE.md | less     # Complete guide
```

🧪 **Test your setup:**
```bash
uv run python test_setup.py
```

## Common Use Cases

### 1. Quick Dataset Test
```bash
./run.sh --data new_data.csv --model all --no-plots
```

### 2. Best Model with Visualizations
```bash
./run.sh --data iris.csv --model svm
```

### 3. Hyperparameter Tuning
```bash
./run.sh --data iris.csv --model mlp --epochs 50 --lr 0.001 --no-plots
./run.sh --data iris.csv --model mlp --epochs 100 --lr 0.01 --no-plots
./run.sh --data iris.csv --model mlp --epochs 150 --lr 0.1 --no-plots
```

### 4. Final Evaluation with Plots
```bash
./run.sh --data iris.csv --model mlp --epochs 100 --lr 0.01
```

## Python API (Alternative)

Prefer Python? Use the API directly:

```python
from PR.train import SVMTrainer

trainer = SVMTrainer("data/iris.csv")
trainer.train()
trainer.eval()
```

## That's All You Need! 🎉

You're ready to:
- ✅ Train models on any CSV dataset
- ✅ Compare different classifiers
- ✅ Tune hyperparameters
- ✅ Generate publication-ready visualizations

**Happy Machine Learning!** 🚀
