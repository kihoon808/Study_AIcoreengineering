import torch
from torch.utils.data import Dataset


class RegressionDataset(Dataset):
    """NumPy 배열을 PyTorch Tensor로 래핑하는 Dataset"""

    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]
