from typing import Optional
import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader


class KaggleDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class KaggleDatasetLoader:
    def __init__(
        self,
        train_path: str,
        test_path: Optional[str] = None,
        test_size: float = 0.2,
        seed: int = 42,
        batch_size: int = 16
    ):
        train_X, train_Y, class_names = self.preprocess(train_path)
        if test_path:
            test_X, test_Y, test_class_names = self.preprocess(test_path)
            assert class_names == test_class_names
        else:
            train_X, test_X, train_Y, test_Y = train_test_split(
                train_X,
                train_Y,
                test_size=test_size,
                random_state=seed,
                stratify=train_Y if len(np.unique(train_Y)) > 1 else None,
            )
        self.train = KaggleDataset(train_X, train_Y)
        self.test = KaggleDataset(test_X, test_Y)
        self.input_dim = train_X.shape[1]
        self.output_dim = len(class_names)
        self.class_names = class_names

        self.train_loader = DataLoader(self.train, batch_size=batch_size, shuffle=True)
        self.test_loader = DataLoader(self.test, batch_size=batch_size, shuffle=True)

    def preprocess(self, path: str):
        df = pd.read_csv(path)
        feature_label = list(df.columns[1:-1])
        target_label = df.columns[-1]
        feature = df[feature_label].values
        target = df[target_label].values

        # Turn string label to numerical label
        if target.dtype.type is np.str_ or target.dtype == object:
            le = LabelEncoder()
            y = le.fit_transform(target)
            class_names = le.classes_
        else:
            y = target.astype(int)
            class_names = [str(i) for i in np.unique(y)]

        scaler = StandardScaler()
        feature = scaler.fit_transform(feature)

        return feature, y, class_names


if __name__ == "__main__":
    dataset = KaggleDatasetLoader("/home/andyjjrt/codes/PR-HW1/Pulsar.csv")
    print(dataset.train.X)
