import torch.nn as nn


class BikeSharingMLP(nn.Module):
    """Bike Sharing 수요 예측을 위한 가변 은닉층 MLP 회귀 모델"""

    def __init__(self, input_dim, hidden_dims=(128, 64), output_dim=1, dropout=0.0):
        super().__init__()

        layers = []
        previous_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(previous_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            previous_dim = hidden_dim

        layers.append(nn.Linear(previous_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, X):
        return self.network(X)
