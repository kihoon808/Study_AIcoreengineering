import torch
from torch.utils.data import Dataset


class BikeSharingDataset(Dataset):
    """Bike Sharing 전처리 특성 및 타깃용 PyTorch Dataset"""

    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]
