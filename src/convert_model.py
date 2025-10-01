import os
import torch
from torchvision import models
import torch.nn as nn

# 1. Define constants
num_classes = 6  # Based on your 'Class Names' output

base_dir = os.path.dirname(__file__)  # directory of this script
model_save_path = os.path.join(base_dir, "scrap_classifier_resnet18.pth")
scripted_model_path = os.path.join(base_dir, "scrap_classifier_scripted.pt")

# 2. Re-create the model structure
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, num_classes)

# Load weights
model.load_state_dict(torch.load(model_save_path, map_location=torch.device('cpu')))
model.eval()

# 3. Dummy input
dummy_input = torch.randn(1, 3, 224, 224)

# 4. Trace & save TorchScript
scripted_model = torch.jit.trace(model, dummy_input)
scripted_model.save(scripted_model_path)

print(f"✅ Model successfully converted and saved to {scripted_model_path}")
