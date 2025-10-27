from typing import Optional
from ucimlrepo import fetch_ucirepo
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

class DatasetLoader:
    def __init__(
        self,
        dataset_id: int,
        test_size: float = 0.2,
        seed: int = 42,
    ):
        self.dataset_id = dataset_id
        self.test_size = test_size
        self.seed = seed
        self.X_train, self.X_test, self.y_train, self.y_test, self.class_names = self.load_data()

    def load_data(self):
        dataset = fetch_ucirepo(id=self.dataset_id)
        X, y, class_names = self.preprocess(dataset)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.seed, stratify=y
        )
        return X_train, X_test, y_train, y_test, class_names

    def preprocess(self, dataset):
        X = dataset.data.features
        y = dataset.data.targets
        # Turn string label to numerical label
        if y.dtypes.iloc[0] == 'object' or y.dtypes.iloc[0] == 'string':
            le = LabelEncoder()
            y = le.fit_transform(y.values.ravel())
            class_names = le.classes_
        else:
            y = y.values.ravel().astype(int)
            class_names = [str(i) for i in np.unique(y)]

        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        return X, y, class_names

    def plot_distribution(self):
        plt.figure(figsize=(12, 6))

        plt.subplot(1, 2, 1)
        sns.countplot(x=self.y_train)
        plt.title("Training Set Class Distribution")
        plt.xticks(ticks=np.arange(len(self.class_names)), labels=self.class_names, rotation=45)

        plt.subplot(1, 2, 2)
        sns.countplot(x=self.y_test)
        plt.title("Testing Set Class Distribution")
        plt.xticks(ticks=np.arange(len(self.class_names)), labels=self.class_names, rotation=45)

        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    loader = DatasetLoader(53)
    loader.plot_distribution()