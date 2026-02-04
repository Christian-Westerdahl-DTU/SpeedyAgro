import torch.nn as nn
from torchvision.models import mobilenet_v3_small

def get_model(num_classes):
    model = mobilenet_v3_small(weights="DEFAULT")
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model