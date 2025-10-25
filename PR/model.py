from typing import Optional
from torch import nn
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import xgboost as xgb


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: list[int] = [10],
        p: Optional[int] = None,
    ):
        super().__init__()
        layers = []
        in_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            if p:
                layers.append(nn.Dropout(p))
            in_dim = h
        layers.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class KNN:
    def __init__(
        self,
        n_neighbors: int = 5,
        weights: str = 'uniform',
        algorithm: str = 'auto',
        metric: str = 'minkowski',
        p: int = 2
    ):
        """
        K-Nearest Neighbors classifier wrapper.
        
        Args:
            n_neighbors: Number of neighbors to use
            weights: Weight function ('uniform' or 'distance')
            algorithm: Algorithm to compute nearest neighbors ('auto', 'ball_tree', 'kd_tree', 'brute')
            metric: Distance metric to use
            p: Power parameter for Minkowski metric (p=2 is Euclidean distance)
        """
        self.model = KNeighborsClassifier(
            n_neighbors=n_neighbors,
            weights=weights,
            algorithm=algorithm,
            metric=metric,
            p=p
        )
        self.is_fitted = False
    
    def fit(self, X, y):
        """Train the KNN model."""
        if isinstance(X, np.ndarray):
            self.model.fit(X, y)
        else:
            # Handle torch tensors
            self.model.fit(X.cpu().numpy(), y.cpu().numpy())
        self.is_fitted = True
        return self
    
    def predict(self, X):
        """Make predictions."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before making predictions")
        if isinstance(X, np.ndarray):
            return self.model.predict(X)
        else:
            # Handle torch tensors
            return self.model.predict(X.cpu().numpy())
    
    def predict_proba(self, X):
        """Predict class probabilities."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before making predictions")
        if isinstance(X, np.ndarray):
            return self.model.predict_proba(X)
        else:
            # Handle torch tensors
            return self.model.predict_proba(X.cpu().numpy())
    
    def score(self, X, y):
        """Return the mean accuracy on the given test data and labels."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before scoring")
        if isinstance(X, np.ndarray):
            return self.model.score(X, y)
        else:
            # Handle torch tensors
            return self.model.score(X.cpu().numpy(), y.cpu().numpy())


class XGBoost:
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.3,
        objective: str = 'multi:softmax',
        eval_metric: str = 'mlogloss',
        random_state: int = 42,
        **kwargs
    ):
        """
        XGBoost classifier wrapper.
        
        Args:
            n_estimators: Number of boosting rounds
            max_depth: Maximum depth of a tree
            learning_rate: Step size shrinkage to prevent overfitting
            objective: Learning objective ('multi:softmax' for multiclass, 'binary:logistic' for binary)
            eval_metric: Evaluation metric ('mlogloss', 'merror', 'auc', etc.)
            random_state: Random seed for reproducibility
            **kwargs: Additional XGBoost parameters
        """
        self.params = {
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'learning_rate': learning_rate,
            'objective': objective,
            'eval_metric': eval_metric,
            'random_state': random_state,
            **kwargs
        }
        self.model = None
        self.is_fitted = False
    
    def fit(self, X, y, eval_set=None, verbose=False):
        """Train the XGBoost model."""
        if isinstance(X, np.ndarray):
            X_train = X
            y_train = y
        else:
            # Handle torch tensors
            X_train = X.cpu().numpy()
            y_train = y.cpu().numpy()
        
        # Adjust objective based on number of classes
        n_classes = len(np.unique(y_train))
        if n_classes == 2 and self.params['objective'] == 'multi:softmax':
            self.params['objective'] = 'binary:logistic'
            self.params['num_class'] = None
        elif n_classes > 2:
            if self.params['objective'] == 'multi:softmax':
                self.params['num_class'] = n_classes
        
        self.model = xgb.XGBClassifier(**self.params)
        
        # Prepare evaluation set if provided
        eval_set_prepared = None
        if eval_set is not None:
            X_val, y_val = eval_set
            if not isinstance(X_val, np.ndarray):
                X_val = X_val.cpu().numpy()
                y_val = y_val.cpu().numpy()
            eval_set_prepared = [(X_val, y_val)]
        
        self.model.fit(
            X_train, 
            y_train, 
            eval_set=eval_set_prepared,
            verbose=verbose
        )
        self.is_fitted = True
        return self
    
    def predict(self, X):
        """Make predictions."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before making predictions")
        if isinstance(X, np.ndarray):
            return self.model.predict(X)
        else:
            # Handle torch tensors
            return self.model.predict(X.cpu().numpy())
    
    def predict_proba(self, X):
        """Predict class probabilities."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before making predictions")
        if isinstance(X, np.ndarray):
            return self.model.predict_proba(X)
        else:
            # Handle torch tensors
            return self.model.predict_proba(X.cpu().numpy())
    
    def score(self, X, y):
        """Return the mean accuracy on the given test data and labels."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before scoring")
        if isinstance(X, np.ndarray):
            return self.model.score(X, y)
        else:
            # Handle torch tensors
            return self.model.score(X.cpu().numpy(), y.cpu().numpy())
    
    def get_feature_importance(self):
        """Get feature importance scores."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before getting feature importance")
        return self.model.feature_importances_
