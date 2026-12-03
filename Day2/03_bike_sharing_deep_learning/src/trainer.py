import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class BikeSharingTrainer:
    """학습, 검증 및 Early Stopping 기반 최적 가중치 복원 Trainer"""

    def __init__(
        self,
        model,
        train_dataset,
        val_dataset,
        learning_rate=0.001,
        batch_size=256,
        weight_decay=0.0001,
        patience=20,
        device=None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)

        self.train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        self.val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        self.patience = patience
        self.history = {"train_loss": [], "val_loss": []}

    def train_one_epoch(self):
        self.model.train()
        total_loss = 0.0

        for X_batch, y_batch in self.train_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            self.optimizer.zero_grad()
            predictions = self.model(X_batch)
            loss = self.criterion(predictions, y_batch)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * len(X_batch)

        return total_loss / len(self.train_loader.dataset)

    def validate(self):
        self.model.eval()
        total_loss = 0.0

        with torch.no_grad():
            for X_batch, y_batch in self.val_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                predictions = self.model(X_batch)
                loss = self.criterion(predictions, y_batch)
                total_loss += loss.item() * len(X_batch)

        return total_loss / len(self.val_loader.dataset)

    def fit(self, epochs=200, model_path=None):
        best_loss = float("inf")
        best_state = None
        patience_count = 0

        for epoch in range(epochs):
            train_loss = self.train_one_epoch()
            val_loss = self.validate()

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)

            if val_loss < best_loss:
                best_loss = val_loss
                best_state = copy.deepcopy(self.model.state_dict())
                patience_count = 0
                if model_path:
                    torch.save(best_state, model_path)
            else:
                patience_count += 1

            if (epoch + 1) % 20 == 0:
                print(
                    f"Epoch [{epoch + 1}/{epochs}] "
                    f"Train Loss: {train_loss:.5f} "
                    f"Val Loss: {val_loss:.5f}"
                )

            if patience_count >= self.patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return self.history
