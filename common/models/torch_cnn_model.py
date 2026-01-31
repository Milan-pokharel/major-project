#common/models/torch_cnn_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class TorchCNNModel:
    """
    Simple CNN for HAM10000 (RGB images, 128x128)
    """

    def __init__(self, num_classes=7):
        self.model = CNN(num_classes=num_classes)

    def init_model(self):
        pass  # model already initialized

    def get_weights(self):
        return {k: v.detach().cpu() for k, v in self.model.state_dict().items()}

    def set_weights(self, weights):
        self.model.load_state_dict(weights)

    def get_gradients(self):
        grads = {}
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                grads[name] = param.grad.detach().cpu()
        return grads


class CNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()

        # 🔹 RGB input (3 channels)
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)

        # After two poolings:
        # 128x128 → 64x64 → 32x32
        self.fc1 = nn.Linear(32 * 32 * 32, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # (B,16,64,64)
        x = self.pool(F.relu(self.conv2(x)))  # (B,32,32,32)

        x = x.view(x.size(0), -1)             # flatten
        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x
