from typing import Optional
from .dataset import KaggleDatasetLoader
from .model import MLP, KNN, XGBoost
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
import numpy as np


def plot_confusion_matrix(y_true, y_pred, class_names, title="Confusion Matrix"):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.show()


def plot_roc_curve(y_true, y_score, n_classes, class_names, title="ROC Curve"):
    """Plot ROC curve for binary classification only."""
    
    print(y_true.shape, y_score.shape, n_classes, class_names)
    # Only plot ROC curve for binary classification
    if n_classes != 2:
        print(f"Skipping ROC curve: Only available for binary classification (dataset has {n_classes} classes)")
        return
    
    # Binary classification - label_binarize returns 1D array
    y_true_bin = label_binarize(y_true, classes=range(n_classes))
    # Reshape to 2D for consistency
    if y_true_bin.ndim == 1:
        y_true_bin = np.column_stack([1 - y_true_bin, y_true_bin])
    
    # Compute ROC curve and ROC area for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    # Plot ROC curves
    plt.figure(figsize=(10, 8))
    colors = plt.cm.get_cmap('tab10')(range(n_classes))
    
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                label=f'{class_names[i]} (AUC = {roc_auc[i]:.2f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


class Trainer:
    def __init__(
        self,
        train_path: str,
        test_path: Optional[str] = None,
        test_size: float = 0.2,
        seed: int = 42,
        batch_size: int = 16,
        lr: float = 1e-2
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dataset_loader = KaggleDatasetLoader(
            train_path, test_path, test_size, seed, batch_size
        )
        self.model = MLP(
            input_dim=self.dataset_loader.input_dim,
            output_dim=self.dataset_loader.output_dim,
        ).to(self.device)
        self.criterion = torch.nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
    
    def accuracy(self, logits, targets):
        preds = torch.argmax(logits, dim=1)
        return (preds == targets).float().mean().item()

    def train(self, epochs: int = 10):
        for epoch in range(1, epochs + 1):
            self.model.train()
            running_loss = 0.0
            running_acc = 0.0
            for xb, yb in self.dataset_loader.train_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                self.optimizer.zero_grad()
                logits = self.model(xb)
                loss = self.criterion(logits, yb)
                loss.backward()
                self.optimizer.step()

                running_loss += loss.item() * xb.size(0)
                running_acc += self.accuracy(logits, yb) * xb.size(0)

            epoch_loss = running_loss / len(self.dataset_loader.train_loader.dataset)
            epoch_acc = running_acc / len(self.dataset_loader.train_loader.dataset)

            self.model.eval()
            val_loss = 0.0
            val_acc = 0.0
            with torch.no_grad():
                for xb, yb in self.dataset_loader.test_loader:
                    xb, yb = xb.to(self.device), yb.to(self.device)
                    logits = self.model(xb)
                    loss = self.criterion(logits, yb)
                    val_loss += loss.item() * xb.size(0)
                    val_acc += self.accuracy(logits, yb) * xb.size(0)
            val_loss /= len(self.dataset_loader.test_loader.dataset)
            val_acc /= len(self.dataset_loader.test_loader.dataset)

            if epoch % 10 == 0 or epoch == 1:
                print(
                    f"Epoch {epoch:03d} | train loss {epoch_loss:.4f} acc {epoch_acc:.4f} | val loss {val_loss:.4f} acc {val_acc:.4f}"
                )
    def eval(self, show_plots=True):
        self.model.eval()
        test_correct = 0
        test_total = 0
        all_preds = []
        all_targets = []
        all_probs = []
        
        with torch.no_grad():
            for xb, yb in self.dataset_loader.test_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                logits = self.model(xb)
                probs = torch.softmax(logits, dim=1)
                preds = logits.argmax(dim=1)
                print(preds, yb)
                
                test_correct += (preds == yb).sum().item()
                test_total += yb.size(0)
                
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(yb.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        accuracy = test_correct / test_total
        print(f"\nFinal test accuracy: {test_correct}/{test_total} = {accuracy:.4f}")
        
        if show_plots:
            # Plot confusion matrix
            plot_confusion_matrix(
                np.array(all_targets), 
                np.array(all_preds),
                self.dataset_loader.class_names,
                title="MLP Confusion Matrix"
            )
            
            # Plot ROC curve
            plot_roc_curve(
                np.array(all_targets),
                np.array(all_preds),
                self.dataset_loader.output_dim,
                self.dataset_loader.class_names,
                title="MLP ROC Curve"
            )
        
        return accuracy

class KNNTrainer:
    def __init__(
        self,
        train_path: str,
        test_path: Optional[str] = None,
        test_size: float = 0.2,
        seed: int = 42,
        batch_size: int = 16,
        n_neighbors: int = 5,
        weights: str = 'uniform',
        algorithm: str = 'auto',
        metric: str = 'minkowski',
        p: int = 2
    ):
        self.dataset_loader = KaggleDatasetLoader(
            train_path, test_path, test_size, seed, batch_size
        )
        self.model = KNN(
            n_neighbors=n_neighbors,
            weights=weights,
            algorithm=algorithm,
            metric=metric,
            p=p
        )
    
    def train(self):
        """Train the KNN model on the training data."""
        # Get all training data
        X_train = self.dataset_loader.train.X.numpy()
        y_train = self.dataset_loader.train.y.numpy()
        
        print("Training KNN model...")
        self.model.fit(X_train, y_train)
        
        # Evaluate on training set
        train_acc = self.model.score(X_train, y_train)
        print(f"Training accuracy: {train_acc:.4f}")
        
        # Evaluate on validation/test set
        X_test = self.dataset_loader.test.X.numpy()
        y_test = self.dataset_loader.test.y.numpy()
        val_acc = self.model.score(X_test, y_test)
        print(f"Validation accuracy: {val_acc:.4f}")
        
        return train_acc, val_acc
    
    def eval(self, show_plots=True):
        """Evaluate the KNN model on the test set."""
        if not self.model.is_fitted:
            raise RuntimeError("Model must be trained before evaluation")
        
        X_test = self.dataset_loader.test.X.numpy()
        y_test = self.dataset_loader.test.y.numpy()
        
        predictions = self.model.predict(X_test)
        probabilities = self.model.predict_proba(X_test)
        test_correct = (predictions == y_test).sum()
        test_total = len(y_test)
        
        accuracy = test_correct / test_total
        print(f"\nFinal test accuracy: {test_correct}/{test_total} = {accuracy:.4f}")
        
        if show_plots:
            # Plot confusion matrix
            plot_confusion_matrix(
                y_test,
                predictions,
                self.dataset_loader.class_names,
                title="KNN Confusion Matrix"
            )
            
            # Plot ROC curve
            plot_roc_curve(
                y_test,
                probabilities,
                self.dataset_loader.output_dim,
                self.dataset_loader.class_names,
                title="KNN ROC Curve"
            )
        
        return accuracy
    
    def predict(self, X):
        """Make predictions on new data."""
        if not self.model.is_fitted:
            raise RuntimeError("Model must be trained before making predictions")
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Predict class probabilities for new data."""
        if not self.model.is_fitted:
            raise RuntimeError("Model must be trained before making predictions")
        return self.model.predict_proba(X)

class XGBoostTrainer:
    def __init__(
        self,
        train_path: str,
        test_path: Optional[str] = None,
        test_size: float = 0.2,
        seed: int = 42,
        batch_size: int = 16,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.3,
        eval_metric: str = 'mlogloss',
        **kwargs
    ):
        self.dataset_loader = KaggleDatasetLoader(
            train_path, test_path, test_size, seed, batch_size
        )
        self.model = XGBoost(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            eval_metric=eval_metric,
            random_state=seed,
            **kwargs
        )
    
    def train(self, verbose=False, early_stopping_rounds=None):
        """Train the XGBoost model on the training data."""
        # Get all training data
        X_train = self.dataset_loader.train.X.numpy()
        y_train = self.dataset_loader.train.y.numpy()
        
        # Get validation data
        X_val = self.dataset_loader.test.X.numpy()
        y_val = self.dataset_loader.test.y.numpy()
        
        print("Training XGBoost model...")
        
        # Add early stopping if specified
        fit_params = {}
        if early_stopping_rounds is not None:
            fit_params['early_stopping_rounds'] = early_stopping_rounds
        
        self.model.fit(
            X_train, 
            y_train, 
            eval_set=(X_val, y_val),
            verbose=verbose
        )
        
        # Evaluate on training set
        train_acc = self.model.score(X_train, y_train)
        print(f"Training accuracy: {train_acc:.4f}")
        
        # Evaluate on validation/test set
        val_acc = self.model.score(X_val, y_val)
        print(f"Validation accuracy: {val_acc:.4f}")
        
        return train_acc, val_acc
    
    def eval(self, show_plots=True):
        """Evaluate the XGBoost model on the test set."""
        if not self.model.is_fitted:
            raise RuntimeError("Model must be trained before evaluation")
        
        X_test = self.dataset_loader.test.X.numpy()
        y_test = self.dataset_loader.test.y.numpy()
        
        predictions = self.model.predict(X_test)
        probabilities = self.model.predict_proba(X_test)
        test_correct = (predictions == y_test).sum()
        test_total = len(y_test)
        
        accuracy = test_correct / test_total
        print(f"\nFinal test accuracy: {test_correct}/{test_total} = {accuracy:.4f}")
        
        if show_plots:
            # Plot confusion matrix
            plot_confusion_matrix(
                y_test,
                predictions,
                self.dataset_loader.class_names,
                title="XGBoost Confusion Matrix"
            )
            
            # Plot ROC curve
            plot_roc_curve(
                y_test,
                probabilities,
                self.dataset_loader.output_dim,
                self.dataset_loader.class_names,
                title="XGBoost ROC Curve"
            )
        
        return accuracy
    
    def predict(self, X):
        """Make predictions on new data."""
        if not self.model.is_fitted:
            raise RuntimeError("Model must be trained before making predictions")
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Predict class probabilities for new data."""
        if not self.model.is_fitted:
            raise RuntimeError("Model must be trained before making predictions")
        return self.model.predict_proba(X)
    
    def get_feature_importance(self):
        """Get feature importance from the trained model."""
        if not self.model.is_fitted:
            raise RuntimeError("Model must be trained before getting feature importance")
        return self.model.get_feature_importance()
