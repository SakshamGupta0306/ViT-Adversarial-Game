
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import os
import gc 
from torch.amp import autocast

# ==========================================
# 1. SETUP
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "./age_vit_baseline_model.pth"
CLEAN_BASE_DIR = "./clean_balanced_dataset_3000"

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


# ==========================================
# FIXED VANILLA QPSO ADVERSARY
# ==========================================
class VanillaQPSOAdversary:
    def __init__(self, model, n_particles=40, iterations=150, epsilon=0.08):
        self.model = model
        self.n_particles = n_particles
        self.iterations = iterations
        self.epsilon = epsilon
        self.eval_batch_size = 20 # Balanced for most GPUs

    def margin_loss(self, logits, y_true):
        # Gather the correct logits for the entire batch
        real = logits.gather(1, y_true.expand(logits.size(0), 1)).squeeze(1)
        # Assuming binary (0 or 1), 1-y_true gives the "other" class
        other = logits.gather(1, (1 - y_true).expand(logits.size(0), 1)).squeeze(1)
        return other - real

    def attack(self, image_path):
        # Memory Cleanup for long runs
        torch.cuda.empty_cache()
        gc.collect()

        img = Image.open(image_path).convert('RGB')
        preprocess = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
        x_raw = preprocess(img).unsqueeze(0).to(DEVICE)
        norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        
        with torch.no_grad():
            y_true = self.model(norm(x_raw)).argmax(dim=1)

            particles = (torch.rand((self.n_particles, 3, 224, 224), device=DEVICE) * 2 - 1) * self.epsilon
            pbest = particles.clone()
            pbest_fitness = torch.full((self.n_particles,), -float('inf'), device=DEVICE)
            gbest = particles[0].clone()
            gbest_fitness = -float('inf')

            for t in range(self.iterations):
                # Batch Evaluation
                for start in range(0, self.n_particles, self.eval_batch_size):
                    end = min(start + self.eval_batch_size, self.n_particles)
                    
                    with autocast(device_type='cuda'):
                        # FIX: Apply perturbation to a batch of raw images
                        x_adv_batch = torch.clamp(x_raw + particles[start:end], 0, 1)
                        # FIX: Process the entire batch through the model
                        logits = self.model(norm(x_adv_batch))
                        # FIX: Calculate fitness for the whole batch
                        fitness = self.margin_loss(logits, y_true).float()

                    # Update Personal Bests for the batch
                    mask = fitness > pbest_fitness[start:end]
                    pbest[start:end][mask] = particles[start:end][mask].clone()
                    pbest_fitness[start:end][mask] = fitness[mask]
                    
                    # Update Global Best
                    if fitness.max() > gbest_fitness:
                        gbest_fitness = fitness.max().item()
                        gbest = particles[start + fitness.argmax()].clone()

                if gbest_fitness > 0: break 

                # Standard QPSO Update Rule
                alpha = 1.0 - (t / self.iterations) * 0.5 
                mbest = pbest.mean(dim=0) 
                
                # Vectorized Update (Much faster than a for-loop over particles)
                phi = torch.rand((self.n_particles, 3, 1, 1), device=DEVICE)
                p_local = phi * pbest + (1 - phi) * gbest
                u = torch.rand((self.n_particles, 3, 1, 1), device=DEVICE)
                L = alpha * torch.abs(mbest - particles)
                jump = L * torch.log(1.0 / (u + 1e-7))
                
                sign = torch.where(torch.rand((self.n_particles, 1, 1, 1), device=DEVICE) > 0.5, 1.0, -1.0)
                particles = p_local + (sign * jump)
                particles.clamp_(-self.epsilon, self.epsilon)

            final_adv = torch.clamp(x_raw + gbest, 0, 1)
            return final_adv, y_true.item(), gbest_fitness > 0

# ==========================================
# 3. FULL DATASET RUNNER
# ==========================================
if __name__ == "__main__":
    OUTPUT_DIR = "./delta_potential_dataset_800"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for c in ['Adult', 'Child']:
        os.makedirs(os.path.join(OUTPUT_DIR, c), exist_ok=True)

    vit = load_trained_model(MODEL_PATH)
    adversary = VanillaQPSOAdversary(vit)
    
    all_images = []
    for c in ['Adult', 'Child']:
        c_path = os.path.join(CLEAN_BASE_DIR, c)
        if os.path.exists(c_path):
            files = [os.path.join(c_path, f) for f in sorted(os.listdir(c_path)) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            all_images.extend([(f, c) for f in files])

    print(f"🚀 Starting Full Run on {len(all_images)} images...")
    success_count = 0
    
    for i, (img_path, class_name) in enumerate(all_images):
        adv_tensor, _, is_fooled = adversary.attack(img_path)
        if is_fooled: success_count += 1
        
        # Save
        status = "FOOLED" if is_fooled else "ROBUST"
        save_name = f"vanilla_{i}_{status}.png"
        save_path = os.path.join(OUTPUT_DIR, class_name, save_name)
        
        img_np = adv_tensor.squeeze().cpu().permute(1, 2, 0).numpy()
        import matplotlib.pyplot as plt
        plt.imsave(save_path, np.clip(img_np, 0, 1))
        
        if (i + 1) % 10 == 0:
            print(f"[{i+1}/{len(all_images)}] Current ASR: {(success_count/(i+1))*100:.2f}%")

    print(f"\n🏁 FINAL ASR: {(success_count/len(all_images))*100:.2f}%")
