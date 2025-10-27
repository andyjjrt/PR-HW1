import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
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

from PR.dataset import DatasetLoader


class BaseTrainer:
    def __init__(self, dataset_id, test_size=0.2, seed=42, cross_val_folds=0):
        self.loader = DatasetLoader(dataset_id, test_size, seed)
        self.model = None
        self.cross_val_folds = cross_val_folds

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
            print(
                classification_report(
                    self.loader.y_test, preds, target_names=self.loader.class_names
                )
            )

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
                plt.savefig("roc.png")

        return accuracy

    def get_feature_importance(self):
        return None

    def tune_hyperparameters(self, param_grid, cv=5):
        if self.model is None:
            raise Exception("Model has not been initialized yet.")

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

    def train(self):
        self.model.fit(self.loader.X_train, self.loader.y_train)

    def tune_hyperparameters(self, cv=5):
        param_grid = {
            "hidden_layer_sizes": [(50,), (100,), (50, 50)],
            "alpha": [0.0001, 0.001, 0.01],
        }
        return super().tune_hyperparameters(param_grid, cv=cv)
