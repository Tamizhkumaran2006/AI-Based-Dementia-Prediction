import torch.nn as nn
import torchvision.models as models

def create_model(num_classes=4):
    model = models.resnet18(pretrained=True)

    # MRI scans are grayscale
    model.conv1 = nn.Conv2d(
        1, 64, kernel_size=7, stride=2, padding=3, bias=False
    )

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model