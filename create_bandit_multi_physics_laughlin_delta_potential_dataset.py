import torch
import torch.nn as nn
import torch.nn.functional as F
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
# 1. SETUP & MODEL CONFIGURATION
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "./age_vit_baseline_model.pth"
SOURCE_FOLDER = "./clean_balanced_dataset_3000"
RESULTS_DIR = "./bandit_multi_physics_dataset_800"

os.makedirs(RESULTS_DIR, exist_ok=True)
for c in ['Adult', 'Child']:
    os.makedirs(os.path.join(RESULTS_DIR, c), exist_ok=True)

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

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
# 2. THE BANDIT BRAIN
# ==========================================
class UCBBandit:
    def __init__(self, n_arms=2, c=2.0):
        self.n_arms = n_arms
        self.c = c
        self.counts = np.zeros(n_arms)
        self.values = np.zeros(n_arms)

    def select_arm(self, t):
        if 0 in self.counts:
            return np.argmin(self.counts)
        ucb_values = self.values + self.c * np.sqrt(np.log(t + 1) / self.counts)
        return np.argmax(ucb_values)

    def update(self, arm, reward):
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] = ((n - 1) / n) * self.values[arm] + (1 / n) * reward

# ==========================================
# 3. PHYSICS PRE-COMPUTATION
# ==========================================
def precompute_laughlin_tables(ns=[1, 3, 5], grid_points=2000):
    grid = np.linspace(-8, 8, grid_points)
    tables = {}
    for n in ns:
        Hn = hermite(n)(grid)
        psi = Hn * np.exp(-0.5 * grid**2)
        Q = np.abs(psi)**2
        norm = trapezoid(Q, grid)
        F = np.cumsum(Q / norm) * (grid[1] - grid[0])
        F /= F[-1]
        tables[n] = {
            'F': torch.tensor(F, device=DEVICE, dtype=torch.float32),
            'grid': torch.tensor(grid, device=DEVICE, dtype=torch.float32)
        }
    return tables

def inverse_cdf_sample(n, shape, tables):
    F = tables[n]['F']
    grid = tables[n]['grid']
    u = torch.rand(shape, device=DEVICE)
    indices = torch.searchsorted(F, u)
    indices = torch.clamp(indices, 0, len(grid) - 1)
    return grid[indices]

# ==========================================
# 4. CORRECTED BANDIT ADVERSARY
# ==========================================
class BanditMultiPhysicsAdversary:
    def __init__(self, model, n_particles=60, iterations=300, epsilon=0.08):
        self.model = model
        self.n_particles = n_particles
        self.iterations = iterations
        self.epsilon = epsilon
        self.eval_batch_size = 12
        self.ns_cycle = [1, 3, 5]
        self.tables = precompute_laughlin_tables(self.ns_cycle)
        self.bandit = UCBBandit(n_arms=2)

    def margin_loss(self, logits, y_true):
        real = logits.gather(1, y_true.unsqueeze(1)).squeeze(1)
        other = logits.gather(1, (1-y_true).unsqueeze(1)).squeeze(1)
        return other - real

    def de_step(self, particles, pbest):
        """Differential Evolution: Helps the swarm jump between local minima."""
        N, _, _, _ = particles.shape  # Unused dimensions replaced with underscores
        idxs = torch.stack([torch.randperm(N)[:3] for _ in range(N)]).to(DEVICE)
        a, b, c = pbest[idxs[:, 0]], pbest[idxs[:, 1]], pbest[idxs[:, 2]]
        mutant = a + 0.8 * (b - c)
        cross_mask = torch.rand_like(particles) < 0.9
        return torch.where(cross_mask, mutant, particles)

    def eda_step(self, pbest, pbest_fitness):
        """EDA: Focuses the swarm on the most successful 'vulnerability heatmap'."""
        N, _, _, _ = pbest.shape  # Consistent shape handling
        num_elites = max(2, N // 4)
        _, top_indices = torch.topk(pbest_fitness.to(torch.float32), num_elites)
        elites = pbest[top_indices]
        mu, sigma = elites.mean(dim=0), elites.std(dim=0) + 0.01
        return mu + sigma * torch.randn_like(pbest)

    def attack(self, image_path):
        # 1. Periodic Memory Management
        torch.cuda.empty_cache()
        gc.collect()

        # 2. Prepare Image and Model Inputs
        img = Image.open(image_path).convert('RGB')
        preprocess = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
        normalize = transforms.Normalize(NORM_MEAN, NORM_STD)
        x_raw = preprocess(img).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            # Initial prediction to target
            y_true = self.model(normalize(x_raw)).argmax(dim=1)
            
            # Initialize Swarm
            particles = (torch.rand((self.n_particles, 3, 224, 224), device=DEVICE) * 2 - 1) * self.epsilon
            pbest = particles.clone()
            pbest_fitness = torch.full((self.n_particles,), -float('inf'), device=DEVICE, dtype=torch.float32)
            gbest, gbest_fitness = particles[0].clone(), -float('inf')

            for t in range(self.iterations):
                # --- A. ACCELERATED PHASE TRANSITION (Temporal Arm Selection) ---
                # After 50% of iterations, we apply 80% pressure toward the Delta Well (Arm 1)
                if t > (self.iterations * 0.5): # This now kicks in at iteration 150
                    if np.random.rand() < 0.8:
                        active_arm = 1
                else:
                    active_arm = self.bandit.select_arm(t)
                
                old_gbest_fitness = gbest_fitness if gbest_fitness != -float('inf') else -10.0

                # --- B. FITNESS EVALUATION (Batching for VRAM) ---
                for start_idx in range(0, self.n_particles, self.eval_batch_size):
                    end_idx = min(start_idx + self.eval_batch_size, self.n_particles)
                    with autocast(device_type='cuda'):
                        # Apply perturbation to raw image and normalize
                        x_adv = torch.clamp(x_raw + particles[start_idx:end_idx], 0, 1)
                        logits = self.model(normalize(x_adv).view(-1, 3, 224, 224))
                        fitness = self.margin_loss(logits, y_true.expand(end_idx-start_idx)).float()

                    # Update Personal Best
                    mask = fitness > pbest_fitness[start_idx:end_idx]
                    pbest[start_idx:end_idx][mask] = particles[start_idx:end_idx][mask].clone()
                    pbest_fitness[start_idx:end_idx][mask] = fitness[mask]
                    
                    # Update Global Best
                    if fitness.max() > gbest_fitness:
                        gbest_fitness = fitness.max().item()
                        gbest = particles[start_idx + fitness.argmax()].clone()

                # --- C. SUCCESS-BONUS REWARD LOGIC ---
                # Weight increases with time to reward "difficult" late-stage flips
                reward_weight = 1.0 + (t / self.iterations) * 5.0 
                improvement = max(0, (gbest_fitness - old_gbest_fitness))
                
                # Bonus if the model is currently FOOLED
                success_bonus = 50.0 if gbest_fitness > 0 else 0.0
                
                reward = (improvement * reward_weight) + success_bonus
                self.bandit.update(active_arm, reward)

                # Early exit if successful
                if gbest_fitness > 0: break 

                # --- D. POSITION UPDATE LOGIC ---
                r = np.random.rand()
                if r < 0.15: # DE Jump (Basin hopping)
                    particles = self.de_step(particles, pbest)
                elif r < 0.25: # EDA Focus (Heatmap refinement)
                    particles = self.eda_step(pbest, pbest_fitness)
                else:
                    # Pure Physics Wavefunction Updates
                    beta = 0.8 * (1.0 - t/self.iterations) + 0.2
                    mbest = pbest.mean(dim=0)
                    phi = torch.rand_like(particles)
                    P = phi * pbest + (1 - phi) * gbest
                    
                    if active_arm == 0: # Laughlin Arm (Diversity/Repulsion)
                        n_val = self.ns_cycle[t % len(self.ns_cycle)]
                        xi = inverse_cdf_sample(n_val, particles.shape, self.tables)
                        L = (2.0 / n_val) * torch.abs(mbest - particles)
                    else: # Delta Well Arm (Tunneling/Focus)
                        u = torch.rand_like(particles)
                        # Double-exponential Inverse CDF (Delta Well)
                        xi = torch.where(u < 0.5, 
                                         torch.log(2*u + 1e-7), 
                                         -torch.log(2*(1-u) + 1e-7))
                        L = torch.abs(mbest - particles)
                    
                    sign = torch.where(torch.rand_like(particles) < 0.5, 1.0, -1.0)
                    particles = P + (sign * beta * L * xi)

                # Maintain Epsilon Constraint
                particles.detach_().clamp_(-self.epsilon, self.epsilon)

            return torch.clamp(x_raw + gbest, 0, 1), y_true.item(), gbest_fitness > 0
# ==========================================
# 5. UPDATED PILOT EXECUTION (50 IMAGES)
# ==========================================
'''if __name__ == "__main__":
    print("🚀 Initializing 50-Image Stratified Pilot...")
    vit = load_trained_model(MODEL_PATH)
    adversary = BanditMultiPhysicsAdversary(vit)
    
    classes = ['Adult', 'Child']
    images = []
    
    # Stratified Sampling: Exactly 25 from each class for a 50-image test
    for c in classes:
        c_path = os.path.join(SOURCE_FOLDER, c)
        if os.path.exists(c_path):
            all_files = sorted([f for f in os.listdir(c_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            # Select first 25 for the pilot
            pilot_files = all_files[:25] 
            for f in pilot_files:
                images.append((os.path.join(c_path, f), c))

    print(f"🔬 Pilot ready with {len(images)} images (25 Adult, 25 Child).")
    
    success_count = 0
    total_processed = 0
    start_time = time.time()

    for i, (img_path, class_name) in enumerate(images):
        try:
            # Run the Bandit-driven attack
            adv_tensor, y_orig, is_fooled = adversary.attack(img_path)
            total_processed += 1
            if is_fooled: success_count += 1
            
            # Save the result
            img_np = adv_tensor.squeeze().cpu().permute(1, 2, 0).numpy()
            img_np = np.clip(img_np * 255, 0, 255).astype(np.uint8) 
            img_pil = Image.fromarray(img_np)
            
            status = "FOOLED" if is_fooled else "ROBUST"
            save_name = f"bandit_pilot50_{i}_{status}.png"
            img_pil.save(os.path.join(RESULTS_DIR, class_name, save_name))
            
            # Logging metrics
            elapsed = time.time() - start_time
            avg_time = elapsed / total_processed
            current_asr = (success_count / total_processed) * 100
            
            print(f"[{total_processed}/50] ASR: {current_asr:.2f}% | "
                  f"L-Val: {adversary.bandit.values[0]:.3f} | "
                  f"D-Val: {adversary.bandit.values[1]:.3f} | "
                  f"Avg Time: {avg_time:.1f}s/img")

        except Exception as e:
            print(f"⚠️ Error on {img_path}: {e}")

    # Final Summary & Scaling Prediction
    total_time = time.time() - start_time
    est_800_time = (total_time / total_processed) * 800 / 3600 # hours

    print("\n" + "="*40)
    print(f"🏁 50-IMAGE PILOT COMPLETE")
    print(f"   Success: {success_count}/{total_processed}")
    print(f"   Pilot ASR: {(success_count/total_processed)*100:.2f}%")
    print(f"   Estimated time for full 800-run: {est_800_time:.2f} hours")
    print("="*40)'''
    
if __name__ == "__main__":
    vit = load_trained_model(MODEL_PATH)
    adversary = BanditMultiPhysicsAdversary(vit)
    
    classes = ['Adult', 'Child']
    images = []
    for c in classes:
        c_path = os.path.join(SOURCE_FOLDER, c)
        for f in sorted(os.listdir(c_path)):
            if f.endswith(('.png', '.jpg', '.jpeg')):
                images.append((os.path.join(c_path, f), c))

    print(f"🚀 Starting Bandit-Driven 800-Image Attack...")
    success_count, start_time = 0, time.time()

    for i, (path, c_name) in enumerate(images):
        adv_tensor, y_orig, is_fooled = adversary.attack(path)
        if is_fooled: success_count += 1
        
        # Save output
        img_np = adv_tensor.squeeze().cpu().permute(1, 2, 0).numpy()
        img_pil = Image.fromarray((np.clip(img_np, 0, 1) * 255).astype(np.uint8))
        status = "FOOLED" if is_fooled else "ROBUST"
        img_pil.save(os.path.join(RESULTS_DIR, c_name, f"bandit_{i}_{status}.png"))
        
        if (i + 1) % 20 == 0:
            asr = (success_count / (i + 1)) * 100
            print(f"[{i+1}/800] ASR: {asr:.2f}% | Laughlin Success: {adversary.bandit.values[0]:.2f} | Delta Success: {adversary.bandit.values[1]:.2f}")

    print(f"\n🏁 FINAL ASR: {(success_count/800)*100:.2f}%")