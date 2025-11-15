import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
)
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.preprocessing import label_binarize
from itertools import cycle
import numpy as np
import os
from datetime import datetime

from PR.dataset import DatasetLoader


class BaseTrainer:
    def __init__(self, dataset_id, test_size=0.2, seed=42, cross_val_folds=0):
        self.loader = DatasetLoader(dataset_id, test_size, seed)
        self.model = None
        self.cross_val_folds = cross_val_folds
        self.dataset_id = dataset_id
        self.model_name = self.__class__.__name__.replace('Trainer', '')
        self.experiment_name = None
        self.output_dir = "results"
    
    def set_experiment_name(self, name):
        """Set a custom experiment name for organizing outputs."""
        self.experiment_name = name
    
    def _get_output_path(self, filename):
        """Get the full output path for a file, creating directories as needed."""
        if self.experiment_name:
            # Create folder structure: results/{dataset_id}/{experiment_name}/
            dir_path = os.path.join(self.output_dir, str(self.dataset_id), self.experiment_name)
        else:
            # Default: results/{dataset_id}/{model_name}/
            dir_path = os.path.join(self.output_dir, str(self.dataset_id), self.model_name)
        
        os.makedirs(dir_path, exist_ok=True)
        return os.path.join(dir_path, filename)

    def train(self, **kwargs):
        raise NotImplementedError

    def eval(self, show_plots=True):
        if self.model is None:
            raise Exception(
                "Model has not been trained yet. Please call train() first."
            )

        if self.cross_val_folds > 1:
            print(f"Running {self.cross_val_folds}-fold cross-validation...")
            scores = cross_val_score(
                self.model,
                self.loader.X_train,
                self.loader.y_train,
                cv=self.cross_val_folds,
            )
            accuracy = scores.mean()
            print(f"Cross-validation accuracy: {accuracy:.4f} (+/- {scores.std() * 2:.4f})")
        else:
            preds = self.model.predict(self.loader.X_test)
            accuracy = accuracy_score(self.loader.y_test, preds)
            print(f"Accuracy on test set: {accuracy:.4f}")

        if show_plots:
            print("\nClassification Report:")
            preds = self.model.predict(self.loader.X_test)
            report = classification_report(
                self.loader.y_test, preds, target_names=self.loader.class_names
            )
            print(report)
            
            # Save classification report to file
            report_filename = self._get_output_path("report.txt")
            with open(report_filename, 'w') as f:
                f.write("Classification Report\n")
                f.write("=" * 50 + "\n\n")
                f.write(report)
                f.write(f"\n\nAccuracy: {accuracy:.4f}\n")
            print(f"Classification report saved to: {report_filename}")

            cm = confusion_matrix(self.loader.y_test, preds)
            plt.figure(figsize=(8, 6))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=self.loader.class_names,
                yticklabels=self.loader.class_names,
            )
            plt.xlabel("Predicted")
            plt.ylabel("Actual")
            plt.title("Confusion Matrix")
            cm_filename = self._get_output_path(f"confusion_matrix.png")
            plt.savefig(cm_filename)
            print(f"Confusion matrix saved to: {cm_filename}")
            plt.show()

            if len(self.loader.class_names) == 2:
                y_score = self.model.predict_proba(self.loader.X_test)

                fpr, tpr, _ = roc_curve(self.loader.y_test, y_score[:, 1])
                roc_auc = auc(fpr, tpr)

                # Plot all ROC curves
                plt.figure(figsize=(8, 6))
                plt.plot(
                    fpr, tpr, lw=2, label="ROC curve (area = {0:0.2f})".format(roc_auc)
                )

                plt.plot([0, 1], [0, 1], "k--", lw=2)
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel("False Positive Rate")
                plt.ylabel("True Positive Rate")
                plt.title("Receiver Operating Characteristic (ROC) Curve")
                plt.legend(loc="lower right")
                roc_filename = self._get_output_path(f"roc_curve.png")
                plt.savefig(roc_filename)
                print(f"ROC curve saved to: {roc_filename}")
                plt.show()

        return accuracy

    def get_feature_importance(self):
        return None

    def tune_hyperparameters(self, param_grid, cv=5):
        if self.model is None:
            raise Exception("Model has not been initialized yet.")

        # Set experiment name for hyperparameter tuning
        self.set_experiment_name(f"{self.model_name}_hyperparameter_tuning_cv{cv}")

        grid_search = GridSearchCV(
            self.model, param_grid, cv=cv, scoring="accuracy", n_jobs=-1
        )
        grid_search.fit(self.loader.X_train, self.loader.y_train)

        print("Best Parameters found: ", grid_search.best_params_)
        print("Best Accuracy found: {:.4f}".format(grid_search.best_score_))

        self.model = grid_search.best_estimator_
        return grid_search.best_params_, grid_search.best_score_


class KNNTrainer(BaseTrainer):
    def __init__(
        self,
        dataset_id,
        test_size=0.2,
        seed=42,
        cross_val_folds=0,
        n_neighbors=5,
        weights="uniform",
        metric="minkowski",
        p=2,
    ):
        super().__init__(dataset_id, test_size, seed, cross_val_folds)
        self.model = KNeighborsClassifier(
            n_neighbors=n_neighbors, weights=weights, metric=metric, p=p
        )
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric
        self.p = p
        # Set default experiment name based on parameters
        if cross_val_folds > 0:
            self.set_experiment_name(f"KNN_n{n_neighbors}_{weights}_{metric}_cv{cross_val_folds}")
        else:
            self.set_experiment_name(f"KNN_n{n_neighbors}_{weights}_{metric}")

    def train(self):
        self.model.fit(self.loader.X_train, self.loader.y_train)

    def tune_hyperparameters(self, cv=5):
        param_grid = {
            "n_neighbors": list(range(1, 21)),
        }
        return super().tune_hyperparameters(param_grid, cv=cv)


class SVMTrainer(BaseTrainer):
    def __init__(
        self,
        dataset_id,
        test_size=0.2,
        seed=42,
        cross_val_folds=0,
        C=1.0,
        kernel='rbf',
        gamma='scale',
    ):
        super().__init__(dataset_id, test_size, seed, cross_val_folds)
        self.model = SVC(
            C=C,
            kernel=kernel,
            gamma=gamma,
            probability=True,
            random_state=seed,
        )
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        # Set default experiment name based on parameters
        if cross_val_folds > 0:
            self.set_experiment_name(f"SVM_C{C}_{kernel}_{gamma}_cv{cross_val_folds}")
        else:
            self.set_experiment_name(f"SVM_C{C}_{kernel}_{gamma}")

    def train(self, verbose=False):
        self.model.fit(self.loader.X_train, self.loader.y_train)

    def get_feature_importance(self):
        if hasattr(self.model, 'coef_'):
            return self.model.coef_
        return None

    def tune_hyperparameters(self, cv=5):
        param_grid = {
            "C": [0.1, 1, 10, 100],
            "gamma": ["scale", "auto"],
        }
        return super().tune_hyperparameters(param_grid, cv=cv)


class MLPTrainer(BaseTrainer):
    def __init__(
        self,
        dataset_id,
        test_size=0.2,
        seed=42,
        cross_val_folds=0,
        hidden_layer_sizes=(100,),
        max_iter=200,
        lr=1e-3,
    ):
        super().__init__(dataset_id, test_size, seed, cross_val_folds)
        self.model = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            max_iter=max_iter,
            random_state=seed,
            learning_rate_init=lr,
            early_stopping=False,
        )
        self.hidden_layer_sizes = hidden_layer_sizes
        self.max_iter = max_iter
        self.lr = lr
        # Set default experiment name based on parameters
        layers_str = "x".join(map(str, hidden_layer_sizes))
        if cross_val_folds > 0:
            self.set_experiment_name(f"MLP_{layers_str}_iter{max_iter}_lr{lr}_cv{cross_val_folds}")
        else:
            self.set_experiment_name(f"MLP_{layers_str}_iter{max_iter}_lr{lr}")

    def train(self):
        self.model.fit(self.loader.X_train, self.loader.y_train)

    def tune_hyperparameters(self, cv=5):
        param_grid = {
            "hidden_layer_sizes": [(50,), (100,), (50, 50)],
            "alpha": [0.0001, 0.001, 0.01],
        }
        return super().tune_hyperparameters(param_grid, cv=cv)


class LDATrainer(BaseTrainer):
    def __init__(
        self,
        dataset_id,
        test_size=0.2,
        seed=42,
        cross_val_folds=0,
    ):
        super().__init__(dataset_id, test_size, seed, cross_val_folds)
        self.model = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
        self.set_experiment_name("LDA_lsqr_auto")

    def train(self):
        self.model.fit(self.loader.X_train, self.loader.y_train)

    def compute_separability(self, X, y):
        """Computes the separability measure (trace of SW^-1 * SB)."""
        n_features = X.shape[1]
        class_labels = np.unique(y)
        
        # Within-class scatter matrix
        SW = np.zeros((n_features, n_features))
        for c in class_labels:
            X_c = X[y == c]
            mean_c = np.mean(X_c, axis=0)
            SW += (X_c - mean_c).T.dot(X_c - mean_c)

        # Between-class scatter matrix
        mean_overall = np.mean(X, axis=0)
        SB = np.zeros((n_features, n_features))
        for c in class_labels:
            n_c = X[y == c].shape[0]
            mean_c = np.mean(X[y == c], axis=0)
            mean_diff = (mean_c - mean_overall).reshape(n_features, 1)
            SB += n_c * (mean_diff).dot(mean_diff.T)

        # Separability measure
        separability = np.trace(np.linalg.pinv(SW).dot(SB))
        return separability

    def eval(self, show_plots=True):
        accuracy = super().eval(show_plots)

        # Compute separability before and after projection
        X_train = self.loader.X_train
        y_train = self.loader.y_train
        
        separability_before = self.compute_separability(X_train, y_train)
        print(f"\nSeparability (before projection): {separability_before:.4f}")

        if self.model.solver != 'lsqr':
            X_train_projected = self.model.transform(X_train)
            separability_after = self.compute_separability(X_train_projected, y_train)
            print(f"Separability (after projection): {separability_after:.4f}")

        return accuracy
