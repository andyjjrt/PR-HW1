#!/usr/bin/env python3
"""
Train a small MLP on the Iris dataset using PyTorch.
Will try to load `iris.csv` from working dir (Kaggle download),
otherwise falls back to sklearn's load_iris.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim

# ---------- Config ----------
CSV_PATH = "/home/andyjjrt/.cache/kagglehub/datasets/abedano/iris-flower-specie-dataset/versions/1/iris_processed.csv"  # produced by kaggle datasets download or local
BATCH_SIZE = 16
LR = 1e-2
EPOCHS = 80
TEST_SIZE = 0.2
RANDOM_SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ---------- Load data (Kaggle CSV or sklearn fallback) ----------
def load_iris_from_csv(path):
    df = pd.read_csv(path)
    # Kaggle iris.csv usually has columns: sepal_length,sepal_width,petal_length,petal_width,species
    # But script is tolerant to column names
    expected_cols = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']
    if set(expected_cols).issubset(df.columns):
        features = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']].values
        labels = df['species'].values
    else:
        # try to be tolerant: last column as species
        features = df.iloc[:, :4].values
        labels = df.iloc[:, 4].values
    return features, labels

def load_iris():
    if os.path.exists(CSV_PATH):
        print(f"Loading dataset from {CSV_PATH}")
        return load_iris_from_csv(CSV_PATH)
    else:
        print("iris.csv not found — falling back to sklearn's load_iris()")
        from sklearn.datasets import load_iris as sk_load_iris
        data = sk_load_iris()
        return data['data'], data['target']  # target already numeric

X_raw, y_raw = load_iris()

# If labels are strings, encode them
if y_raw.dtype.type is np.str_ or y_raw.dtype == object:
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    class_names = le.classes_
else:
    y = y_raw.astype(int)
    class_names = [str(i) for i in np.unique(y)]

X = X_raw.astype(float)

# Standardize features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y if len(np.unique(y))>1 else None
)

# ---------- PyTorch dataset ----------
class IrisDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_ds = IrisDataset(X_train, y_train)
test_ds  = IrisDataset(X_test, y_test)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

# ---------- MLP model ----------
class MLP(nn.Module):
    def __init__(self, input_dim=4, hidden_dims=[32, 16], num_classes=3, p=0.2):
        super().__init__()
        layers = []
        in_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p))
            in_dim = h
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

num_classes = len(np.unique(y))
model = MLP(input_dim=X.shape[1], hidden_dims=[64,32], num_classes=num_classes, p=0.2).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# ---------- Training loop ----------
def accuracy(logits, targets):
    preds = torch.argmax(logits, dim=1)
    return (preds == targets).float().mean().item()

for epoch in range(1, EPOCHS+1):
    model.train()
    running_loss = 0.0
    running_acc = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * xb.size(0)
        running_acc += accuracy(logits, yb) * xb.size(0)

    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_acc  = running_acc / len(train_loader.dataset)

    # validation
    model.eval()
    val_loss = 0.0
    val_acc = 0.0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = model(xb)
            loss = criterion(logits, yb)
            val_loss += loss.item() * xb.size(0)
            val_acc += accuracy(logits, yb) * xb.size(0)
    val_loss /= len(test_loader.dataset)
    val_acc  /= len(test_loader.dataset)

    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch:03d} | train loss {epoch_loss:.4f} acc {epoch_acc:.4f} | val loss {val_loss:.4f} acc {val_acc:.4f}")

# ---------- Final evaluation ----------
model.eval()
test_correct = 0
test_total = 0
with torch.no_grad():
    for xb, yb in test_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        logits = model(xb)
        preds = logits.argmax(dim=1)
        test_correct += (preds == yb).sum().item()
        test_total += yb.size(0)
print(f"\nFinal test accuracy: {test_correct}/{test_total} = {test_correct/test_total:.4f}")

# Save model and scaler/label encoder (if any)
SAVE_PATH = "iris_mlp.pth"
torch.save({
    "model_state_dict": model.state_dict(),
    "scaler_mean": scaler.mean_,
    "scaler_scale": scaler.scale_,
    "class_names": list(class_names)
}, SAVE_PATH)
print(f"Saved model to {SAVE_PATH}")
