import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import os
import gc 
from torch.amp import autocast
from scipy.special import hermite
from scipy.integrate import trapezoid
import time

# ==========================================
# 1. SETUP & CONFIGURATION
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "./age_vit_baseline_model.pth"
CLEAN_BASE_DIR = "./clean_balanced_dataset_3000"
FINAL_OUTPUT_DIR = "./laughlin+de+eda_qpso_poisoned_dataset_800"

# Create output structure
os.makedirs(FINAL_OUTPUT_DIR, exist_ok=True)
for c in ['Adult', 'Child']:
    os.makedirs(os.path.join(FINAL_OUTPUT_DIR, c), exist_ok=True)

def load_trained_model(path):
    model = models.vit_b_16()
    num_features = model.heads.head.in_features
    model.heads.head = nn.Sequential(
        nn.Linear(num_features, 512), nn.ReLU(),
        nn.Dropout(0.3), nn.Linear(512, 2)
    )
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        print(f"✅ Model loaded from {path}")
    return model.to(DEVICE).eval()

# ==========================================
# 2. PHYSICS ENGINE (Pre-computation)
# ==========================================
def precompute_laughlin_tables(ns=[1, 3, 5], grid_points=2000):
    """Precomputes the Laughlin Wavefunction statistics."""
    grid = np.linspace(-8, 8, grid_points)
    tables = {}
    for n in ns:
        Hn = hermite(n)(grid)
        psi = Hn * np.exp(-0.5 * grid**2)
        Q = np.abs(psi)**2
        norm = trapezoid(Q, grid)
        Q_norm = Q / norm
        F = np.cumsum(Q_norm) * (grid[1] - grid[0])
        F /= F[-1]
        tables[n] = {
            'F': torch.tensor(F, device=DEVICE, dtype=torch.float32),
            'grid': torch.tensor(grid, device=DEVICE, dtype=torch.float32)
        }
    return tables

def inverse_cdf_sample(n, shape, tables):
    """Samples from the Laughlin distribution using Inverse CDF."""
    F = tables[n]['F']
    grid = tables[n]['grid']
    u = torch.rand(shape, device=DEVICE)
    indices = torch.searchsorted(F, u)
    indices = torch.clamp(indices, 0, len(grid) - 1)
    return grid[indices]

# ==========================================
# 3. ATTACK ENGINE (Multimodal Laughlin)
# ==========================================
class LaughlinQPSOAdversary:
    def __init__(self, model, n_particles=40, iterations=150, epsilon=0.08):
        self.model = model
        self.n_particles = n_particles
        self.iterations = iterations
        self.epsilon = epsilon
        self.eval_batch_size = 12 # Kept low to prevent OOM
        # Cycle through Laughlin states 1 (Exploit), 3, 5 (Explore)
        self.ns_cycle = [1, 3, 5] 
        self.tables = precompute_laughlin_tables(self.ns_cycle)

    def margin_loss(self, logits, y_true):
        real = logits.gather(1, y_true.unsqueeze(1)).squeeze(1)
        other = logits.gather(1, (1-y_true).unsqueeze(1)).squeeze(1)
        return other - real

    def attack(self, image_path):
        # 1. Clear Memory
        torch.cuda.empty_cache()
        gc.collect()

        # 2. Prepare Image
        img = Image.open(image_path).convert('RGB')
        preprocess = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
        normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        
        x_raw = preprocess(img).unsqueeze(0).to(DEVICE)
        
        # 3. Optimization Loop (No Gradients)
        with torch.no_grad():
            y_true = self.model(normalize(x_raw[0]).unsqueeze(0)).argmax(dim=1)

            particles = (torch.rand((self.n_particles, 3, 224, 224), device=DEVICE) * 2 - 1) * self.epsilon
            pbest = particles.clone()
            pbest_fitness = torch.full((self.n_particles,), -float('inf'), device=DEVICE, dtype=torch.float16)
            gbest = particles[0].clone()
            gbest_fitness = -float('inf')

            for t in range(self.iterations):
                # Evaluate Fitness (in batches)
                for start_idx in range(0, self.n_particles, self.eval_batch_size):
                    end_idx = min(start_idx + self.eval_batch_size, self.n_particles)
                    with autocast(device_type='cuda'):
                        x_adv = torch.clamp(x_raw + particles[start_idx:end_idx], 0, 1)
                        logits = self.model(normalize(x_adv).view(-1, 3, 224, 224))
                        fitness = self.margin_loss(logits, y_true.expand(end_idx-start_idx))

                    mask = fitness > pbest_fitness[start_idx:end_idx]
                    pbest[start_idx:end_idx][mask] = particles[start_idx:end_idx][mask].clone()
                    pbest_fitness[start_idx:end_idx][mask] = fitness[mask]
                    
                    if fitness.max() > gbest_fitness:
                        gbest_fitness = fitness.max().item()
                        gbest = particles[start_idx + fitness.argmax()].clone()
                    
                    del x_adv, logits, fitness, mask

                if gbest_fitness > 0: break 

                # Update Particles
                beta = 1.0 - (0.5 * t / self.iterations)
                C = pbest.mean(dim=0)
                n = self.ns_cycle[t % len(self.ns_cycle)] # Cycle n
                
                xi = inverse_cdf_sample(n, particles.shape, self.tables)
                phi = torch.rand_like(particles)
                P = phi * pbest + (1 - phi) * gbest
                L = (2.0 / n) * torch.abs(C - particles)
                sign = torch.where(torch.rand_like(particles) < 0.5, 1.0, -1.0)
                
                particles = P + (sign * beta * L * xi)
                particles.clamp_(-self.epsilon, self.epsilon)

            final_adv = torch.clamp(x_raw + gbest, 0, 1)
            return final_adv, y_true.item(), gbest_fitness > 0
        
class HybridLaughlinAdversary(LaughlinQPSOAdversary):
    def __init__(self, model, n_particles=40, iterations=150, epsilon=0.08):
        super().__init__(model, n_particles, iterations, epsilon)
        self.de_prob = 0.2
        self.eda_prob = 0.1

    def de_step(self, particles, pbest, gbest):
        """Differential Evolution: Helps the swarm jump between local minima."""
        N, C, H, W = particles.shape
        idxs = torch.stack([torch.randperm(N)[:3] for _ in range(N)]).to(DEVICE)
        a, b, c = pbest[idxs[:, 0]], pbest[idxs[:, 1]], pbest[idxs[:, 2]]
        mutant = a + 0.5 * (b - c)
        cross_mask = torch.rand_like(particles) < 0.7
        return torch.where(cross_mask, mutant, particles)

    def eda_step(self, pbest, pbest_fitness):
        """EDA: Focuses the swarm on the most successful 'vulnerability heatmap'."""
        N, C, H, W = pbest.shape
        num_elites = max(1, N // 5)
        _, top_indices = torch.topk(pbest_fitness.to(torch.float32), num_elites)
        elites = pbest[top_indices]
        mu = elites.mean(dim=0)
        sigma = elites.std(dim=0) + 1e-6
        return mu + sigma * torch.randn((N, C, H, W), device=DEVICE)

    def attack(self, image_path):
        torch.cuda.empty_cache()
        gc.collect()

        img = Image.open(image_path).convert('RGB')
        preprocess = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
        normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        x_raw = preprocess(img).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            y_true = self.model(normalize(x_raw[0]).unsqueeze(0)).argmax(dim=1)
            particles = (torch.rand((self.n_particles, 3, 224, 224), device=DEVICE) * 2 - 1) * self.epsilon
            pbest = particles.clone()
            # Initialize as float32
            pbest_fitness = torch.full((self.n_particles,), -float('inf'), device=DEVICE, dtype=torch.float32)
            gbest = particles[0].clone()
            gbest_fitness = -float('inf')

            for t in range(self.iterations):
                for start_idx in range(0, self.n_particles, self.eval_batch_size):
                    end_idx = min(start_idx + self.eval_batch_size, self.n_particles)
                    with autocast(device_type='cuda'):
                        x_adv = torch.clamp(x_raw + particles[start_idx:end_idx], 0, 1)
                        logits = self.model(normalize(x_adv).view(-1, 3, 224, 224))
                        # FIX: Cast fitness to .float() to match pbest_fitness dtype
                        fitness = self.margin_loss(logits, y_true.expand(end_idx-start_idx)).float()

                    mask = fitness > pbest_fitness[start_idx:end_idx]
                    pbest[start_idx:end_idx][mask] = particles[start_idx:end_idx][mask].clone()
                    pbest_fitness[start_idx:end_idx][mask] = fitness[mask]
                    
                    if fitness.max() > gbest_fitness:
                        gbest_fitness = fitness.max().item()
                        gbest = particles[start_idx + fitness.argmax()].clone()

                if gbest_fitness > 0: break 

                # ... (Rest of your update logic: DE, EDA, Laughlin) ...
                r = np.random.rand()
                if r < self.de_prob:
                    particles = self.de_step(particles, pbest, gbest)
                elif r < (self.de_prob + self.eda_prob):
                    particles = self.eda_step(pbest, pbest_fitness)
                else:
                    beta = 1.0 - (0.5 * t / self.iterations)
                    C = pbest.mean(dim=0)
                    n_val = 3 if t > (self.iterations // 2) else 5
                    xi = inverse_cdf_sample(n_val, particles.shape, self.tables)
                    phi = torch.rand_like(particles)
                    P = phi * pbest + (1 - phi) * gbest
                    L = (2.0 / n_val) * torch.abs(C - particles)
                    sign = torch.where(torch.rand_like(particles) < 0.5, 1.0, -1.0)
                    particles = P + (sign * beta * L * xi)

                particles.clamp_(-self.epsilon, self.epsilon)

            return torch.clamp(x_raw + gbest, 0, 1), y_true.item(), gbest_fitness > 0

# ==========================================
# 4. EXECUTION
# ==========================================
if __name__ == "__main__":
    print("🚀 Starting FULL 800-Image Laughlin Experiment...")
    vit = load_trained_model(MODEL_PATH)
    adversary = HybridLaughlinAdversary(vit)
    
    total_fooled = 0
    total_processed = 0
    start_time = time.time()

    for c in ['Adult', 'Child']:
        clean_path = os.path.join(CLEAN_BASE_DIR, c)
        files = sorted(os.listdir(clean_path))
        
        print(f"📂 Processing Class: {c} ({len(files)} images)")
        
        for i, f in enumerate(files):
            if not f.endswith(('.png', '.jpg', '.jpeg')): continue
            
            full_path = os.path.join(clean_path, f)
            
            # Attack
            adv_tensor, _, is_fooled = adversary.attack(full_path)
            total_processed += 1
            if is_fooled: total_fooled += 1
            
            # SAVE SAFELY (Float -> UInt8 -> PNG)
            # This ensures the image looks correct and not like noise
            img_np = adv_tensor.squeeze().cpu().permute(1, 2, 0).numpy()
            img_np = np.clip(img_np * 255, 0, 255).astype(np.uint8) 
            img_pil = Image.fromarray(img_np)
            
            status = "FOOLED" if is_fooled else "ROBUST"
            save_name = f"laughlin_{i}_{status}.png"
            img_pil.save(os.path.join(FINAL_OUTPUT_DIR, c, save_name))
            
            if total_processed % 20 == 0:
                elapsed = time.time() - start_time
                print(f"   [{total_processed}/800] ASR: {(total_fooled/total_processed)*100:.2f}% | Time: {elapsed:.0f}s")

    print("\n" + "="*40)
    print(f"🏁 EXPERIMENT COMPLETE")
    print(f"   Total Images: {total_processed}")
    print(f"   Total Success: {total_fooled}")
    print(f"   Final ASR: {(total_fooled/total_processed)*100:.2f}%")
    print("="*40)