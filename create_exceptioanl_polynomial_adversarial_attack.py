import torch
import torch.nn as nn
from torch.amp import autocast
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.integrate import trapezoid

# ==========================================
# 1. EXCEPTIONAL POLYNOMIAL SAMPLER
# ==========================================
class X1ExceptionalLaguerreSampler:
    """
    X1-exceptional Laguerre ground state (deletion mutation).
    Creates a probability distribution with a structural "node" (a gap).
    """
    _cache = {}

    @classmethod
    def _build_table(cls, d, a=1.8, grid_range=(0.0, 8.0), n_points=2000):
        key = (round(d, 4), round(a, 3))
        if key in cls._cache:
            return cls._cache[key]
        
        y_grid = np.linspace(grid_range[0], grid_range[1], n_points)
        sqrt2_a = np.sqrt(2.0) * a
        exp_neg = np.exp(-sqrt2_a * y_grid)
        exp_neg2 = np.exp(-2.0 * a * y_grid)
        
        # Ordinary Morse ground state
        log_psi0 = -d * exp_neg - (d - 0.5) * sqrt2_a * y_grid
        psi0 = np.exp(log_psi0 - np.max(log_psi0))
        
        # Exceptional factor (creates the gap)
        numerator = 1.0 - np.sqrt(2.0) * d * exp_neg2
        denominator = 2.0 * d - 1.0 + np.sqrt(2.0) * d * exp_neg2
        denominator = np.maximum(denominator, 1e-12)
        exc_factor = numerator / denominator
        
        psi = psi0 * exc_factor
        pdf = psi ** 2
        total = trapezoid(pdf, y_grid)
        pdf /= total
        
        dx = y_grid[1] - y_grid[0]
        cdf = np.cumsum(pdf) * dx
        cdf /= cdf[-1]
        
        cdf_aug = np.concatenate([[0.0], cdf])
        y_aug = np.concatenate([[y_grid[0]], y_grid])
        table = interp1d(cdf_aug, y_aug, kind='linear', bounds_error=False,
                         fill_value=(y_grid[0], y_grid[-1]))
        cls._cache[key] = table
        return table

    @classmethod
    def sample(cls, shape, d, a=1.8):
        table = cls._build_table(d, a)
        u = np.random.uniform(0, 1, size=shape)
        return torch.tensor(table(u), dtype=torch.float32)

# ==========================================
# 2. EXCEPTIONAL ADVERSARY (Batched)
# ==========================================
class ExceptionalAdversary:
    """
    Applies the X1-Laguerre distribution as an adversarial dropout mask.
    """
    def __init__(self, model, iterations=100, alpha=0.002, epsilon=0.08, d=2.5, a=1.8):
        self.model = model
        self.iterations = iterations
        self.alpha = alpha
        self.epsilon = epsilon
        self.d = d  # DNA hydrogen bond depth parameter
        self.a = a  # Morse width parameter
        
        self.loss_fn = nn.CrossEntropyLoss(reduction='sum')
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def _norm(self, x):
        return (x - self.mean.to(x.device)) / self.std.to(x.device)

    def attack_batch(self, x_raw, y_true):
        x_adv = x_raw.clone().detach()
        x_adv = x_adv + torch.empty_like(x_adv).uniform_(-self.epsilon, self.epsilon)
        x_adv = torch.clamp(x_adv, 0, 1).requires_grad_(True)
        
        fooled_mask = torch.zeros_like(y_true, dtype=torch.bool)

        for t in range(self.iterations):
            with autocast(device_type='cuda'):
                logits = self.model(self._norm(x_adv))
                loss = self.loss_fn(logits, y_true)

            grad = torch.autograd.grad(loss, x_adv, retain_graph=False)[0]
            grad_norm = grad / (grad.abs().mean(dim=(1, 2, 3), keepdim=True) + 1e-8)
            
            # Sample the exceptional polynomial deletion mask
            xi = X1ExceptionalLaguerreSampler.sample(x_adv.shape, self.d, self.a).to(x_adv.device)
            
            # Apply the dropout mask to the adversarial gradient
            A = grad_norm * xi
            
            # Hybrid QPSO/PGD Step
            x_new = x_adv + self.alpha * torch.sign(A)

            delta = torch.clamp(x_new - x_raw, -self.epsilon, self.epsilon)
            x_adv = torch.clamp(x_raw + delta, 0, 1).detach()
            x_adv.requires_grad_(True)

            with torch.no_grad():
                current_preds = self.model(self._norm(x_adv)).argmax(dim=1)
                fooled_mask = (current_preds != y_true)
                if fooled_mask.all():
                    break
                    
        return x_adv.detach(), fooled_mask

# ==========================================
# 3. BATCHED RUNNER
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
    OUTPUT_DIR = "./exceptional_attack_dataset_800"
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

    # Initialize the Exceptional attacker
    adversary = ExceptionalAdversary(
        model=vit,
        iterations=100,
        alpha=0.002,
        epsilon=0.08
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

    print(f"🚀 Starting Batched Exceptional X1-Laguerre attack on {len(all_images)} images...")
    
    success_count = 0
    total_processed = 0

    for batch_imgs, batch_labels, batch_paths in dataloader:
        batch_imgs = batch_imgs.to(DEVICE)
        batch_labels = batch_labels.to(DEVICE)

        adv_batch, fooled_mask = adversary.attack_batch(batch_imgs, batch_labels)
        
        success_count += fooled_mask.sum().item()
        total_processed += len(batch_labels)

        # Save images
        adv_batch_np = adv_batch.cpu().permute(0, 2, 3, 1).numpy()
        for i in range(len(batch_paths)):
            orig_path = batch_paths[i]
            class_name = os.path.basename(os.path.dirname(orig_path))
            status = "FOOLED" if fooled_mask[i].item() else "ROBUST"
            save_name = f"exceptional_{total_processed - len(batch_labels) + i}_{status}.png"
            save_path = os.path.join(OUTPUT_DIR, class_name, save_name)
            
            plt.imsave(save_path, np.clip(adv_batch_np[i], 0, 1))

        print(f"[{total_processed}/{len(all_images)}] Current ASR: {(success_count/total_processed)*100:.2f}%")

    print(f"\n🏁 FINAL ASR (Exceptional Attack): {(success_count/len(all_images))*100:.2f}%")