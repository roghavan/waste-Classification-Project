import os
import shutil
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision 
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

# --- Matplotlib Backend Fix (Prevents script from hanging on plt.show() in some environments) ---
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns
# ---------------------------------------------------------------------------------------------------

# =====================
# 1. DATA PREPARATION
# =====================
original_dataset = "/Users/raghavan/Desktop/intern project/try1/dataset-resized"
base_dir = "./waste_split"
# Files/directories to ignore during class folder traversal (crucial for macOS)
IGNORE_FILES = ['.DS_Store', '__MACOSX']

# --- CRITICAL FIX: CLEANUP STEP ---
if os.path.exists(base_dir):
    print(f"⚠️ Found existing split directory '{base_dir}'. Deleting for a clean split...")
    # This ensures no old .DS_Store files in the split directories interfere with ImageFolder
    shutil.rmtree(base_dir) 
# ----------------------------------

# Filter out non-directory files and ignored files (like .DS_Store)
class_names_to_process = [d for d in os.listdir(original_dataset) 
                          if os.path.isdir(os.path.join(original_dataset, d)) and d not in IGNORE_FILES]


# Create train/val split
print("⏳ Creating train/val split...")
os.makedirs(base_dir, exist_ok=True) # Recreate base dir

# 1. Create subdirectories
for split in ["train", "val"]:
    for cls in class_names_to_process:
        cls_path = os.path.join(base_dir, split, cls)
        os.makedirs(cls_path, exist_ok=True)

# 2. Split 80% train, 20% val and copy files
for cls in class_names_to_process:
    cls_path = os.path.join(original_dataset, cls)
        
    # Filter for only supported image extensions, excluding .DS_Store if present in subdirs
    images = [f for f in os.listdir(cls_path) 
              if f.endswith(('.jpg', '.png', '.jpeg', '.ppm', '.bmp', '.pgm', '.tif', '.tiff', '.webp')) 
              and f not in IGNORE_FILES]
    
    if not images:
        print(f"⚠️ Warning: No valid images found in {cls_path}. Skipping.")
        continue
        
    random.shuffle(images)
    split_idx = int(0.8 * len(images))
    train_imgs, val_imgs = images[:split_idx], images[split_idx:]

    for img in train_imgs:
        shutil.copy(os.path.join(cls_path, img), os.path.join(base_dir, "train", cls, img))
    for img in val_imgs:
        shutil.copy(os.path.join(cls_path, img), os.path.join(base_dir, "val", cls, img))

print("✅ Dataset split into train/val successfully!")


# Image transformations
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ImageFolder will now only see valid class directories
train_dataset = datasets.ImageFolder(root=f"{base_dir}/train", transform=train_transform)
val_dataset = datasets.ImageFolder(root=f"{base_dir}/val", transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

class_names = train_dataset.classes
num_classes = len(class_names)
print(f"Class Names: {class_names}")

# =====================
# 2. MODEL
# =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
# Updated to use modern weights argument
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1) 

# Replace final layer for our classes
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, num_classes)
model = model.to(device)

# Loss & optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
# Added a scheduler for better training
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

# =====================
# 3. TRAINING LOOP
# =====================
num_epochs = 10
print("\n🚀 Starting Training...")
for epoch in range(num_epochs):
    model.train()
    running_loss, running_corrects = 0, 0
    for i, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        _, preds = torch.max(outputs, 1)
        running_loss += loss.item() * images.size(0)
        running_corrects += torch.sum(preds == labels.data)
            
    scheduler.step() # Update learning rate
    epoch_loss = running_loss / len(train_dataset)
    epoch_acc = running_corrects.double() / len(train_dataset)
    print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")


# =====================
# 4. EVALUATION
# =====================
print("\n🔎 Starting Evaluation...")
model.eval()
y_true, y_pred = [], []
with torch.no_grad():
    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())

# Classification Report
print("\nClassification Report:\n", classification_report(y_true, y_pred, target_names=class_names))

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names, cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png") # Save the plot instead of trying to display it
print("✅ Confusion Matrix saved as confusion_matrix.png")

# =====================
# 5. SAVE MODEL
# =====================
model_save_path = "scrap_classifier_resnet18.pth"
torch.save(model.state_dict(), model_save_path)
print(f"✅ Model saved successfully as {model_save_path}")