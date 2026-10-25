import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, classification_report

# ==========================================
# 1. CONFIGURATION & PATHS
# ==========================================
# Update these to match your server's paths
DEST_PATH = "./CDAC_curated_age_data_25" 
MODEL_SAVE_PATH = "./age_vit_baseline_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# High-Performance Settings for 35GB VRAM & 585k Images
BATCH_SIZE = 512 
NUM_WORKERS = 8
EPOCHS = 10

# ==========================================
# 2. DATA SANITIZATION (PREVENTS CRASHES)
# ==========================================
def sanitize_dataset(path):
    """Scans for unreadable or corrupt images and removes them."""
    print("🚀 Starting Data Sanitization...", flush=True)
    removed = 0
    valid_exts = ('.jpg', '.jpeg', '.png', '.webp')
    
    for root, _, files in os.walk(path):
        for filename in files:
            if filename.lower().endswith(valid_exts):
                file_path = os.path.join(root, filename)
                try:
                    with Image.open(file_path) as img:
                        img.verify() 
                except Exception:
                    print(f"⚠️ Removing corrupt image: {file_path}", flush=True)
                    os.remove(file_path)
                    removed += 1
    print(f"✅ Sanitization complete. Removed {removed} files.\n", flush=True)

# Run sanitization before starting
if os.path.exists(DEST_PATH):
    sanitize_dataset(DEST_PATH)

# ==========================================
# 3. DATA LOADING & AUGMENTATION
# ==========================================
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandAugment(num_ops=2, magnitude=12),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.25) 
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Loading and Splitting
full_dataset = datasets.ImageFolder(DEST_PATH)
indices = np.arange(len(full_dataset))
np.random.shuffle(indices)
split = int(0.8 * len(full_dataset))

train_data = Subset(datasets.ImageFolder(DEST_PATH, transform=train_transform), indices[:split])
val_data = Subset(datasets.ImageFolder(DEST_PATH, transform=val_transform), indices[split:])

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, 
                          num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True)
val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False, 
                        num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True)

# ==========================================
# 4. MODEL SETUP (TRANSFER LEARNING)
# ==========================================
print("📦 Initializing Pre-trained ViT-Base-16...", flush=True)
model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)

# Modify Head for Age Classification (2 Classes)
num_features = model.heads.head.in_features
model.heads.head = nn.Sequential(
    nn.Linear(num_features, 512),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(512, 2)
)
model = model.to(DEVICE)

# Differential Learning Rates
optimizer = optim.AdamW([
    {'params': model.heads.parameters(), 'lr': 1e-3},
    {'params': [p for n, p in model.named_parameters() if "heads" not in n], 'lr': 1e-5}
], weight_decay=0.05)

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
scaler = torch.amp.GradScaler('cuda')

# ==========================================
# 5. TRAINING LOOP (WITH FAST LOGGING)
# ==========================================
print(f"🚀 Starting Training on {len(train_data)} images...", flush=True)
best_f1 = 0

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    
    # Track time and progress
    print(f"🚩 Starting Epoch {epoch+1}/{EPOCHS} with {len(train_loader)} batches...", flush=True)
    
    for i, (images, labels) in enumerate(train_loader):
        images, labels = images.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
        
        optimizer.zero_grad()
        with torch.amp.autocast('cuda'):
            outputs = model(images)
            loss = criterion(outputs, labels)
            
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        running_loss += loss.item()

        # EVERY 10 BATCHES: Show progress immediately (flush=True)
        if i % 10 == 0:
            print(f"Epoch {epoch+1} | Batch {i}/{len(train_loader)} | Loss: {loss.item():.4f}", flush=True)

    scheduler.step()

    # --- Validation Phase ---
    print(f"🧪 Validating Epoch {epoch+1}...", flush=True)
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            with torch.amp.autocast('cuda'):
                outputs = model(images)
            _, pred = torch.max(outputs, 1)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Calculate Epoch Metrics
    acc = 100 * (np.array(all_preds) == np.array(all_labels)).mean()
    f1 = f1_score(all_labels, all_preds, average='binary')
    
    print(f"✅ Epoch {epoch+1} Results | Loss: {running_loss/len(train_loader):.4f} | Acc: {acc:.2f}% | F1: {f1:.4f}", flush=True)

    # Save Best Model
    if f1 > best_f1:
        best_f1 = f1
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"🌟 Best model updated & saved: {MODEL_SAVE_PATH}", flush=True)

print(f"\n🏆 Training Finished. Highest F1 Score reached: {best_f1:.4f}", flush=True)