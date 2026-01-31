

# # common/models/torch_resnet_model.py
# import torch
# import torch.nn as nn
# import torchvision.models as models


# class TorchResNetModel:
#     """
#     Pretrained ResNet18 with frozen backbone (Strategy A)
#     """

#     def __init__(self, num_classes=7):
#         self.model = self._build_model(num_classes)

#     def _build_model(self, num_classes):
#         # 1. Load pretrained ResNet18
#         model = models.resnet18(
#             weights=models.ResNet18_Weights.IMAGENET1K_V1
#         )

#         # 2. Freeze early layers (layer1), unfreeze later layers for fine-tuning
#         for param in model.layer1.parameters():
#             param.requires_grad = False

#         # Unfreeze layer2, layer3, layer4 for better adaptation to HAM10000
#         for param in model.layer2.parameters():
#             param.requires_grad = True
#         for param in model.layer3.parameters():
#             param.requires_grad = True
#         for param in model.layer4.parameters():
#             param.requires_grad = True
#         for param in model.bn1.parameters():
#             param.requires_grad = True

#         # 3. Replace classifier head
#         in_features = model.fc.in_features
#         model.fc = nn.Linear(in_features, num_classes)

#         return model

#     def init_model(self):
#         pass  # already initialized

#     def get_weights(self):
#         return {k: v.detach().cpu() for k, v in self.model.state_dict().items()}

#     def set_weights(self, weights):
#         self.model.load_state_dict(weights)

#     def get_gradients(self):
#         grads = {}
#         for name, param in self.model.named_parameters():
#             if param.requires_grad and param.grad is not None:
#                 grads[name] = param.grad.detach().cpu()
#         return grads



# worker/worker_model.py (or wherever TorchResNetModel lives)

from common.ml_interfaces.model_adapter import ModelAdapter
import torch
import torch.nn as nn
import torchvision.models as models


class TorchResNetModel(ModelAdapter):
    def __init__(self, num_classes=7, lr=0.001):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._build_model(num_classes).to(self.device)

        self.loss_fn = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=lr
        )

    def _build_model(self, num_classes):
        model = models.resnet18(
            weights=models.ResNet18_Weights.IMAGENET1K_V1
        )

        # Freeze early layers
        for name, param in model.named_parameters():
            if name.startswith(("conv1", "bn1", "layer1")):
                param.requires_grad = False

        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    def init_model(self):
        """Set model to training mode"""
        self.model.train()

    def get_weights(self):
        """Return model weights for server aggregation"""
        return {k: v.detach().cpu() for k, v in self.model.state_dict().items()}

    def set_weights(self, weights):
        """Load weights received from server"""
        self.model.load_state_dict(weights)
        self.model.to(self.device)

    def get_gradients(self):
        """Return gradients after backprop (for distributed training)"""
        gradients = {}
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                gradients[name] = param.grad.detach().cpu()
        return gradients
