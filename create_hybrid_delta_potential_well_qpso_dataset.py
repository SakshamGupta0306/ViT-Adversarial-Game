import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
import os
import matplotlib.pyplot as plt
import time
import gc

# ==========================================
# 1. SETUP & MODEL LOADING
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "./age_vit_baseline_model.pth" 
SOURCE_FOLDER = "./clean_balanced_dataset_3000"
RESULTS_DIR = "./hybrid_qpso_dataset_3000"

# Create proper subfolder structure for the new dataset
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
        print(f"✅ Loaded weights from {path}")
    return model.to(DEVICE).eval()

inference_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD)
])

def denormalize(tensor):
    mean = torch.tensor(NORM_MEAN).to(DEVICE).view(1, 3, 1, 1)
    std = torch.tensor(NORM_STD).to(DEVICE).view(1, 3, 1, 1)
    return tensor * std + mean

# ==========================================
# 2. HYBRID ADVERSARY ENGINE (Keeping your logic)
# ==========================================
class HybridQPSOAdversary:
    def __init__(self, model, n_particles=60, iterations=150, epsilon=0.08):
        self.model = model
        self.n_particles = n_particles
        self.iterations = iterations
        self.epsilon = epsilon
        self.eval_batch_size = 20 # Reduced slightly for 800-run stability

    def margin_loss(self, logits, y_true):
        real = logits.gather(1, y_true.unsqueeze(1)).squeeze(1)
        other = logits.gather(1, (1 - y_true).unsqueeze(1)).squeeze(1)
        return other - real

    def attack(self, image_path):
        # Periodic Memory Flush
        torch.cuda.empty_cache()
        gc.collect()

        img = Image.open(image_path).convert('RGB')
        x_orig = inference_transform(img).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            y_true = self.model(x_orig).argmax(dim=1)

        particles = (torch.rand((self.n_particles, 3, 224, 224), device=DEVICE) * 2 - 1) * self.epsilon
        particles.requires_grad = True 
        pbest = particles.detach().clone()
        pbest_fitness = torch.full((self.n_particles,), -float('inf'), device=DEVICE)
        gbest = particles[0].detach().clone()
        gbest_fitness = -float('inf')

        for t in range(self.iterations):
            for start_idx in range(0, self.n_particles, self.eval_batch_size):
                end_idx = min(start_idx + self.eval_batch_size, self.n_particles)
                x_adv_batch = torch.clamp(x_orig + particles[start_idx:end_idx], -2.5, 2.5)
                outputs = self.model(x_adv_batch)
                fitness_chunk = self.margin_loss(outputs, y_true.expand(end_idx - start_idx))
                
                mask = fitness_chunk > pbest_fitness[start_idx:end_idx]
                pbest[start_idx:end_idx][mask] = particles[start_idx:end_idx][mask].detach()
                pbest_fitness[start_idx:end_idx][mask] = fitness_chunk[mask].detach()
                
                if fitness_chunk.max() > gbest_fitness:
                    gbest_fitness = fitness_chunk.max().item()
                    gbest = particles[start_idx + fitness_chunk.argmax()].detach().clone()

            if t % 10 == 0:
                temp_x = (x_orig + particles).detach().requires_grad_(True)
                temp_out = self.model(temp_x)
                loss = self.margin_loss(temp_out, y_true.expand(self.n_particles)).sum()
                loss.backward()
                with torch.no_grad():
                    particles += 0.015 * temp_x.grad.sign()

            if gbest_fitness > 0: break

            # Quantum Position Update
            alpha = 0.8 * (1.0 - t / self.iterations) + 0.2 
            mbest = pbest.mean(dim=0)
            with torch.no_grad():
                phi = torch.rand((self.n_particles, 3, 1, 1), device=DEVICE)
                p_point = phi * pbest + (1 - phi) * gbest
                u = torch.rand((self.n_particles, 3, 1, 1), device=DEVICE)
                L = alpha * torch.abs(mbest - particles)
                jump = L * torch.log(1.0 / (u + 1e-7))
                sign = torch.where(torch.rand((self.n_particles, 1, 1, 1), device=DEVICE) > 0.5, 1.0, -1.0)
                particles = p_point + (sign * jump)
                particles.clamp_(-self.epsilon, self.epsilon)

        final_adv_tensor = torch.clamp(denormalize(x_orig + gbest), 0, 1)
        with torch.no_grad():
            final_normalized = transforms.Normalize(NORM_MEAN, NORM_STD)(final_adv_tensor.squeeze(0)).unsqueeze(0)
            final_output = self.model(final_normalized)
            final_pred = final_output.argmax(dim=1).item()
            final_conf = F.softmax(final_output, dim=1)[0][final_pred].item()

        return final_adv_tensor, y_true.item(), final_pred, final_conf

# ==========================================
# 3. FULL DATASET RUNNER (800 IMAGES)
# ==========================================
if __name__ == "__main__":
    model = load_trained_model(MODEL_PATH)
    adversary = HybridQPSOAdversary(model)
    
    # 1. SORT CLASSES: Ensures 'Adult' comes before 'Child' (alphabetical)
    classes = sorted(['Adult', 'Child']) 
    images = []
    
    for c in classes:
        c_path = os.path.join(SOURCE_FOLDER, c)
        if os.path.exists(c_path):
            # 2. SORT FILENAMES: Ensures img_001, img_002 order
            class_files = sorted(os.listdir(c_path)) 
            for f in class_files:
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    images.append((os.path.join(c_path, f), c))

    print(f"🔥 Starting Full Hybrid Attack on {len(images)} images in Sorted Order...")
    # ... rest of your code remains the same ...
    
    success_count = 0
    start_time = time.time()

    for i, (img_path, class_name) in enumerate(images):
        try:
            # Run attack
            adv_tensor, p_orig, p_adv, conf = adversary.attack(img_path)
            is_fooled = p_orig != p_adv
            if is_fooled: success_count += 1
            
            # SAVE THE POISONED IMAGE
            # High-quality save into class folder
            status = "FOOLED" if is_fooled else "ROBUST"
            save_name = f"hybrid_{i}_{status}.png"
            save_path = os.path.join(RESULTS_DIR, class_name, save_name)
            
            # Convert tensor to Image and save
            img_np = adv_tensor.squeeze().cpu().permute(1, 2, 0).numpy()
            plt.imsave(save_path, np.clip(img_np, 0, 1))
            
            # Logging
            if (i + 1) % 10 == 0:
                elapsed = time.time() - start_time
                current_asr = (success_count / (i + 1)) * 100
                print(f"[{i+1}/{len(images)}] ASR: {current_asr:.2f}% | Elapsed: {elapsed:.0f}s")
                
        except Exception as e:
            print(f"Skipping {img_path}: {e}")

    print("\n" + "="*40)
    print(f"🏁 FINAL REPORT")
    print(f"   Total Success: {success_count}/{len(images)}")
    print(f"   Final ASR: {(success_count/len(images))*100:.2f}%")
    print(f"   Dataset Location: {RESULTS_DIR}")
    print("="*40)