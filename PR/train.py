from typing import Optional
from .dataset import KaggleDatasetLoader
from .model import MLP
import torch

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
    def eval(self):
        self.model.eval()
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for xb, yb in self.dataset_loader.test_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                logits = self.model(xb)
                preds = logits.argmax(dim=1)
                test_correct += (preds == yb).sum().item()
                test_total += yb.size(0)
        print(f"\nFinal test accuracy: {test_correct}/{test_total} = {test_correct/test_total:.4f}")
