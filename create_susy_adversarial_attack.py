import torch
import torch.nn as nn
from torch.amp import autocast
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
import os
import gc
import matplotlib.pyplot as plt

# ==========================================
# 1. SUSY ADVERSARY (DNA/Morse Upgraded)
# ==========================================
class SUSYAdversary:
    """
    Adversarial attack based on SUSY quantum mechanics.
    The update rule: x_{t+1} = x_t + alpha * sign( grad(CE_Loss) - gamma * W(x_t) )
    where W(x) mimics the superpotential of the DNA Morse potential.
    """
    def __init__(self, model, iterations=100, alpha=0.002, epsilon=0.08,
                 superpotential='morse', beta=5.0, dna_a=1.8, dna_b=1.0,
                 use_hamiltonian=False, n_hmc_steps=5, mass_scale=0.1):
        self.model = model
        self.iterations = iterations
        self.alpha = alpha  # Reduced from 0.01 to 0.002 for smooth convergence
        self.epsilon = epsilon
        self.superpotential_type = superpotential
        self.beta = beta
        self.dna_a = dna_a 
        self.dna_b = dna_b 
        
        # Precompute normalization tensors
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.loss_fn = nn.CrossEntropyLoss(reduction='sum')

    def superpotential(self, x, x_clean):
        """
        Compute W(x) – the vector field mimicking the shape-invariant partner potential.
        W(0) = 0 so it shapes the perturbation rather than arbitrarily biasing it.
        """
        delta = x - x_clean
        
        if self.superpotential_type == 'morse':
            # Creates a localized Morse-like well around the clean pixel.
            return torch.sign(delta) * (1.0 - torch.exp(-self.beta * torch.abs(delta)))
        elif self.superpotential_type == 'tanh':
            return torch.tanh(self.beta * delta)
        elif self.superpotential_type == 'linear':
            return delta
        else:
            raise ValueError(f"Unknown superpotential: {self.superpotential_type}")

    def _norm(self, x):
        """Apply ImageNet normalization dynamically mapped to the input device."""
        mean = self.mean.to(x.device)
        std = self.std.to(x.device)
        return (x - mean) / std

    def attack_batch(self, x_raw, y_true, gamma=0.05):
        """
        Batched generation of adversarial examples with normalized SUSY-PGD.
        gamma: Controls the strength of the Morse physics prior.
        """
        x_adv = x_raw.clone().detach()
        # Random start within epsilon ball prevents gradient masking
        x_adv = x_adv + torch.empty_like(x_adv).uniform_(-self.epsilon, self.epsilon)
        x_adv = torch.clamp(x_adv, 0, 1).requires_grad_(True)
        
        fooled_mask = torch.zeros_like(y_true, dtype=torch.bool)

        for t in range(self.iterations):
            with autocast(device_type='cuda'):
                logits = self.model(self._norm(x_adv))
                # Standard CrossEntropy - we want to MAXIMIZE this to fool the network
                loss = self.loss_fn(logits, y_true)

            grad = torch.autograd.grad(loss, x_adv, retain_graph=False)[0]
            
            # Normalize gradient to prevent vanishing/exploding signals
            grad_norm = grad / (grad.abs().mean(dim=(1, 2, 3), keepdim=True) + 1e-8)
            
            # Compute physics prior
            W = self.superpotential(x_adv, x_raw)
            
            # Combine: Ascent on adversarial gradient, descent on physics energy (spring back)
            A = grad_norm - gamma * W

            # Hybrid PGD-SUSY Step
            x_new = x_adv + self.alpha * torch.sign(A)

            # Project back to epsilon bounds
            delta = torch.clamp(x_new - x_raw, -self.epsilon, self.epsilon)
            x_adv = torch.clamp(x_raw + delta, 0, 1).detach()
            x_adv.requires_grad_(True)

            # Check if all images in batch are fooled
            with torch.no_grad():
                current_logits = self.model(self._norm(x_adv))
                current_preds = current_logits.argmax(dim=1)
                fooled_mask = (current_preds != y_true)
                if fooled_mask.all():
                    break
                    
        return x_adv.detach(), fooled_mask
# ==========================================
# 2. BATCHED RUNNER
# ==========================================
class ForensicDataset(Dataset):
    def __init__(self, image_paths, labels, transform):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        return self.transform(img), self.labels[idx], self.image_paths[idx]

if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL_PATH = "./age_vit_baseline_model.pth"
    CLEAN_BASE_DIR = "./clean_balanced_dataset_800"
    OUTPUT_DIR = "./susy_attack_dataset_800"
    BATCH_SIZE = 32

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for c in ['Adult', 'Child']:
        os.makedirs(os.path.join(OUTPUT_DIR, c), exist_ok=True)

    def load_trained_model(path):
        model = models.vit_b_16()
        num_features = model.heads.head.in_features
        model.heads.head = nn.Sequential(
            nn.Linear(num_features, 512), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(512, 2)
        )
        if os.path.exists(path):
            model.load_state_dict(torch.load(path, map_location=DEVICE))
        return model.to(DEVICE).eval()

    vit = load_trained_model(MODEL_PATH)

    # Initialize the upgraded attacker
    adversary = SUSYAdversary(
        model=vit,
        iterations=100,
        alpha=0.01,
        epsilon=0.08,
        superpotential='morse', # Upgraded to DNA physics 
        beta=5.0
    )

    # Gather data
    all_images = []
    all_labels = []
    class_map = {'Adult': 0, 'Child': 1} 
    
    for c in ['Adult', 'Child']:
        c_path = os.path.join(CLEAN_BASE_DIR, c)
        if os.path.exists(c_path):
            files = [os.path.join(c_path, f) for f in sorted(os.listdir(c_path))
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            all_images.extend(files)
            all_labels.extend([class_map[c]] * len(files))

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    dataset = ForensicDataset(all_images, all_labels, preprocess)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    print(f"🚀 Starting Batched SUSY Morse attack on {len(all_images)} images...")
    
    success_count = 0
    total_processed = 0

    for batch_imgs, batch_labels, batch_paths in dataloader:
        batch_imgs = batch_imgs.to(DEVICE)
        batch_labels = batch_labels.to(DEVICE)

        # Attack the whole batch at once
        adv_batch, fooled_mask = adversary.attack_batch(batch_imgs, batch_labels)
        
        success_count += fooled_mask.sum().item()
        total_processed += len(batch_labels)

        # Save images
        adv_batch_np = adv_batch.cpu().permute(0, 2, 3, 1).numpy()
        for i in range(len(batch_paths)):
            orig_path = batch_paths[i]
            class_name = os.path.basename(os.path.dirname(orig_path))
            status = "FOOLED" if fooled_mask[i].item() else "ROBUST"
            save_name = f"susy_{total_processed - len(batch_labels) + i}_{status}.png"
            save_path = os.path.join(OUTPUT_DIR, class_name, save_name)
            
            plt.imsave(save_path, np.clip(adv_batch_np[i], 0, 1))

        print(f"[{total_processed}/{len(all_images)}] Current ASR: {(success_count/total_processed)*100:.2f}%")

    print(f"\n🏁 FINAL ASR (SUSY Morse Attack): {(success_count/len(all_images))*100:.2f}%")