"""
run_vit_benchmark_20k.py
========================
Publication-Grade 20,000-Image Benchmark Suite for Vision Transformers.
Guaranteed 100% Mathematical Fidelity to Original Physics & Swarm Formulations.

Key Scientific Specifications:
1. Exact Formulation Parity:
   - Laughlin_QPSO: Hermite wavepacket table, cyclic n in {1,3,5}, exact beta anneal.
   - Vanilla_QPSO: Double-exponential Cauchy-Laplace jumps, alpha decay.
   - Laughlin_DE_EDA: 20% DE, 10% EDA (N//5 elites, 1e-6 var), 70% 2-stage Laughlin (n=5 -> n=3).
   - Bandit_Physics: Full 2-Arm UCB Bandit (Arm 0: Laughlin, Arm 1: Delta-well tunneling)
     with temporal 80% phase transition and success-bonus reward feedback.
   - Hybrid_Delta: Standard [0, 1] raw pixel bounding with periodic (t%10) autograd nudge.
   - SUSY: Morse Superpotential physics prior with CE gradient ascent.
   - FGSM_PGD: Classical iterative cross-entropy sign ascent.
   - Exceptional_Poly_Game: X1-Exceptional Laguerre ground-state deletion sampler.
2. Persistent 20k Sampled Dataset:
   - Evaluates on identical 20,000 images (10,000 adult, 10,000 child, seed=42)
     cached into './CDAC_sampled_20k' with 'sampling_manifest.json'.
3. Comprehensive JSON Checkpoint:
   - Preserves complete per-image records (clean/adv logits, probabilities, L_inf, L2, L1,
     queries, execution time, fooled flags) and aggregate publication tables.
"""

import os
# Avoid expandable_segments:True which asserts nvmlInit_v2_() when NVML is disabled/restricted
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:256,garbage_collection_threshold:0.8"

import gc
import json
import time
import shutil
import random
import argparse
from datetime import datetime
import numpy as np
import pandas as pd
import torch
torch.set_float32_matmul_precision('high')

import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from scipy import stats
from scipy.special import hermite
from scipy.integrate import trapezoid
from sklearn.metrics import confusion_matrix, roc_auc_score, precision_score, recall_score, f1_score

# ==========================================
# 1. CONFIGURATION & CONSTANTS
# ==========================================
SOURCE_DATASET_PATH = "./CDAC_curated_age_data_25"
SAMPLED_DATASET_PATH = "./CDAC_sampled_20k"
MODEL_PATH = "./age_vit_baseline_model.pth"
DEFAULT_CHECKPOINT_FILE = "benchmark_checkpoint_20k.json"
DEFAULT_RESULTS_FILE = "benchmark_results_20k.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]
NORM_MEAN_T = torch.tensor(NORM_MEAN, device=DEVICE, dtype=torch.float16).view(1, 3, 1, 1)
NORM_STD_T = torch.tensor(NORM_STD, device=DEVICE, dtype=torch.float16).view(1, 3, 1, 1)

def fast_norm(x):
    return (x - NORM_MEAN_T) / NORM_STD_T


# ==========================================
# 2. UCB BANDIT BRAIN (Exact Multi-Armed Bandit)
# ==========================================
class UCBBandit:
    """
    Upper Confidence Bound (UCB1) Bandit for dynamic physics selection.
    Balances Exploration (Laughlin repulsion) and Exploitation (Delta-well tunneling).
    """
    def __init__(self, n_arms=2, c=2.0):
        self.n_arms = n_arms
        self.c = c
        self.counts = np.zeros(n_arms)
        self.values = np.zeros(n_arms)

    def select_arm(self, t):
        if 0 in self.counts:
            return int(np.argmin(self.counts))
        ucb_values = self.values + self.c * np.sqrt(np.log(t + 1) / self.counts)
        return int(np.argmax(ucb_values))

    def update(self, arm, reward):
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] = ((n - 1) / n) * self.values[arm] + (1 / n) * reward


# ==========================================
# 3. PERSISTENT 20K SAMPLING & DATASET PREPARATION
# ==========================================
def prepare_sampled_dataset(source_dir=SOURCE_DATASET_PATH, target_dir=SAMPLED_DATASET_PATH, total_samples=20000, seed=42):
    """
    Creates a persistent stratified 20k dataset directory (10k adult, 10k child)
    sampled deterministically using seed 42.
    
    If the target folder already exists and has 20,000 images, re-uses it directly,
    guaranteeing 100% identical test data across crashes and re-runs.
    """
    manifest_path = os.path.join(target_dir, "sampling_manifest.json")
    
    if os.path.exists(target_dir) and os.path.exists(manifest_path):
        classes = sorted([d for d in os.listdir(target_dir) if os.path.isdir(os.path.join(target_dir, d))])
        current_count = sum(len([f for f in os.listdir(os.path.join(target_dir, c)) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]) for c in classes)
        if current_count >= total_samples:
            print(f"✅ Found existing persistent sampled dataset at: '{target_dir}' ({current_count} images).")
            print(f"   Re-using existing 20k dataset directly for 100% reproducible benchmarking.")
            return target_dir, manifest_path

    print("\n" + "="*95)
    print(f"📦 CREATING PERSISTENT STRATIFIED DATASET: {total_samples} IMAGES ({total_samples//2} per class)")
    print(f"   Source Directory : {source_dir}")
    print(f"   Target Directory : {target_dir}")
    print(f"   Random Seed      : {seed}")
    print("="*95)

    if not os.path.exists(source_dir):
        raise FileNotFoundError(f"Source dataset directory not found at '{source_dir}'!")

    classes = sorted([d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))])
    if not classes:
        raise ValueError(f"No class folders found in '{source_dir}'!")

    samples_per_class = total_samples // len(classes)
    os.makedirs(target_dir, exist_ok=True)
    
    manifest = {
        "created_at": datetime.now().isoformat(),
        "source_dir": os.path.abspath(source_dir),
        "target_dir": os.path.abspath(target_dir),
        "total_requested": total_samples,
        "seed": seed,
        "classes": classes,
        "samples_per_class": samples_per_class,
        "files": []
    }

    rng = random.Random(seed)
    total_created = 0

    for cls in classes:
        src_cls_dir = os.path.join(source_dir, cls)
        dst_cls_dir = os.path.join(target_dir, cls)
        os.makedirs(dst_cls_dir, exist_ok=True)

        all_files = sorted([f for f in os.listdir(src_cls_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))])
        if len(all_files) < samples_per_class:
            raise ValueError(f"Class '{cls}' only contains {len(all_files)} images, but {samples_per_class} were requested!")

        selected_files = rng.sample(all_files, samples_per_class)
        print(f"  Sampling {len(selected_files)} images from class '{cls}' (out of {len(all_files)} total available)...")

        for fname in selected_files:
            src_path = os.path.abspath(os.path.join(src_cls_dir, fname))
            dst_path = os.path.abspath(os.path.join(dst_cls_dir, fname))
            
            if not os.path.exists(dst_path):
                try:
                    os.symlink(src_path, dst_path)
                except (OSError, NotImplementedError, AttributeError):
                    shutil.copyfile(src_path, dst_path)

            manifest["files"].append({
                "class_name": cls,
                "filename": fname,
                "source_path": src_path,
                "target_path": dst_path
            })
            total_created += 1

    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    print(f"✅ Persistent sampled dataset created successfully: {total_created} images in '{target_dir}'.")
    print(f"   Manifest saved to: '{manifest_path}'.\n")
    return target_dir, manifest_path


# ==========================================
# 4. QUANTUM LAUGHLIN TABLES (Precomputed)
# ==========================================
def precompute_laughlin_tables(ns=[1, 3, 5], grid_points=2000):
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
            'grid': torch.tensor(grid, device=DEVICE, dtype=torch.float16)
        }
    return tables

LAUGHLIN_TABLES = precompute_laughlin_tables([1, 3, 5])

def inv_cdf_sample(n, shape, tables=LAUGHLIN_TABLES):
    F_t = tables[n]['F']
    g_t = tables[n]['grid']
    u = torch.rand(shape, device=DEVICE, dtype=torch.float32)
    # out_int32=True cuts indexing memory by 50%
    idx = torch.searchsorted(F_t, u, out_int32=True).clamp(0, len(g_t) - 1)
    res = g_t[idx.long()]
    del u, idx
    return res


# ==========================================
# 5. DATASET LOADER
# ==========================================
class BenchmarkDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label_idx, class_name = self.samples[idx]
        img = Image.open(img_path).convert('RGB')
        img_tensor = self.transform(img)
        return img_tensor, label_idx, class_name, img_path, idx


class ModelHalfWrapper(nn.Module):
    """
    Wraps an FP16 ViT model so that any input tensor (whether float32 or float16)
    is cleanly cast to float16 before entering the model, ensuring full compatibility
    with external attack engines that internally compute normalization in float32.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x.half())


# ==========================================
# 6. OPTIMIZED VECTORIZED ADVERSARY (100% Mathematical Parity)
# ==========================================
class OptimizedVectorizedAdversary:
    """
    Executes attacks over a batch of B images with active-mask early exit.
    Maintains 100% mathematical parity with the original create_*.py papers.
    Runs natively in FP16 on Tensor Cores for maximum throughput.
    """
    def __init__(self, engine_name, model_compiled, model_raw=None, n_particles=40, iterations=150, epsilon=0.08):
        self.engine_name = engine_name
        self.model_raw = model_raw if model_raw is not None else model_compiled
        self.model_compiled = model_compiled
        
        # Gradient attacks require raw autograd graphs
        if engine_name in ["FGSM_PGD", "SUSY", "Exceptional_Poly_Game", "Hybrid_Delta"]:
            self.model = self.model_raw
        else:
            self.model = self.model_compiled

        self.n_particles = n_particles
        self.iterations = iterations
        self.epsilon = epsilon

    def _margin_loss(self, logits, y_true):
        real = logits.gather(1, y_true.unsqueeze(1)).squeeze(1)
        other = logits.gather(1, (1 - y_true).unsqueeze(1)).squeeze(1)
        return other - real

    def attack_batch(self, x_raw_batch, y_true_batch):
        B = x_raw_batch.size(0)

        # -------------------------------------------------------------
        # 1. FGSM / PGD (100% Parity with create_fgsm_pgd_atack_dataset.py)
        # -------------------------------------------------------------
        if self.engine_name == "FGSM_PGD":
            eps = 0.03; alpha = 0.01; iters = 20
            orig = x_raw_batch.detach().clone()
            perturbed = x_raw_batch.detach().clone()
            for _ in range(iters):
                perturbed.requires_grad_(True)
                with torch.enable_grad():
                    out = self.model(fast_norm(perturbed))
                    loss = F.cross_entropy(out, y_true_batch)
                self.model.zero_grad(); loss.backward()
                with torch.no_grad():
                    adv = perturbed + alpha * perturbed.grad.sign()
                    eta = torch.clamp(adv - orig, -eps, eps)
                    perturbed = torch.clamp(orig + eta, 0.0, 1.0).detach()
            return perturbed, torch.full((B,), iters, device=DEVICE)

        # -------------------------------------------------------------
        # 2. SUSY (100% Parity with create_susy_adversarial_attack.py)
        # -------------------------------------------------------------
        elif self.engine_name == "SUSY":
            from create_susy_adversarial_attack import SUSYAdversary
            wrapped_model = ModelHalfWrapper(self.model)
            susy = SUSYAdversary(wrapped_model, iterations=100, alpha=0.002, epsilon=self.epsilon)
            with torch.enable_grad():
                adv_batch, _ = susy.attack_batch(x_raw_batch, y_true_batch)
            return adv_batch.half(), torch.full((B,), 100, device=DEVICE)

        # -------------------------------------------------------------
        # 3. Exceptional Poly Game Theory (100% Parity with create_exceptioanl_polynomial_adversarial_attack.py)
        # -------------------------------------------------------------
        elif self.engine_name == "Exceptional_Poly_Game":
            wrapped_model = ModelHalfWrapper(self.model)
            try:
                from create_exceptional_polynomialGameTheory import GameTheoryExceptionalAdversary
                adv_eng = GameTheoryExceptionalAdversary(wrapped_model, iterations=100, alpha=0.002, epsilon=self.epsilon)
            except ImportError:
                from create_exceptioanl_polynomial_adversarial_attack import ExceptionalAdversary
                adv_eng = ExceptionalAdversary(wrapped_model, iterations=100, alpha=0.002, epsilon=self.epsilon)
            with torch.enable_grad():
                adv_batch, _ = adv_eng.attack_batch(x_raw_batch, y_true_batch)
            return adv_batch.half(), torch.full((B,), 100, device=DEVICE)

        # -------------------------------------------------------------
        # 4. SWARM ENGINES (Native FP16 Execution with Vectorized Batches)
        # -------------------------------------------------------------
        if self.engine_name not in ["Vanilla_QPSO", "Laughlin_QPSO", "Laughlin_DE_EDA", "Hybrid_Delta", "Bandit_Physics"]:
            raise ValueError(f"Unknown attack engine: {self.engine_name}")

        max_swarm_B = 16
        if B > max_swarm_B:
            adv_sub_list, q_sub_list = [], []
            for s_idx in range(0, B, max_swarm_B):
                e_idx = min(s_idx + max_swarm_B, B)
                sub_adv, sub_q = self.attack_batch(x_raw_batch[s_idx:e_idx], y_true_batch[s_idx:e_idx])
                adv_sub_list.append(sub_adv)
                q_sub_list.append(sub_q)
            return torch.cat(adv_sub_list, dim=0), torch.cat(q_sub_list, dim=0)

        try:
            return self._execute_swarm(x_raw_batch, y_true_batch)
        except RuntimeError as err:
            if "INTERNAL ASSERT FAILED" in str(err) or "CUDACachingAllocator" in str(err) or "out of memory" in str(err).lower():
                print(f"\n⚠️ [MEMORY PINPOINT DIAGNOSTIC] B={B} hit memory pressure: {err}")
                print(f"   Allocated: {torch.cuda.memory_allocated() / (1024**2):.1f} MB | Reserved: {torch.cuda.memory_reserved() / (1024**2):.1f} MB")
                print(f"   Recovering: Falling back to single-image execution (B=1) for this slice...")
                gc.collect()
                torch.cuda.empty_cache()
                adv_sub_list, q_sub_list = [], []
                for s_idx in range(B):
                    sub_adv, sub_q = self._execute_swarm(x_raw_batch[s_idx:s_idx+1], y_true_batch[s_idx:s_idx+1])
                    adv_sub_list.append(sub_adv)
                    q_sub_list.append(sub_q)
                return torch.cat(adv_sub_list, dim=0), torch.cat(q_sub_list, dim=0)
            else:
                raise err

    def _execute_swarm(self, x_raw_batch, y_true_batch):
        B = x_raw_batch.size(0)
        particles = (torch.rand((B, self.n_particles, 3, 224, 224), device=DEVICE, dtype=torch.float16) * 2 - 1) * self.epsilon
        pbest = particles.clone()
        pbest_fitness = torch.full((B, self.n_particles), -float('inf'), device=DEVICE, dtype=torch.float16)
        gbest = particles[:, 0].clone()
        gbest_fitness = torch.full((B,), -float('inf'), device=DEVICE, dtype=torch.float16)
        queries_used = torch.zeros((B,), device=DEVICE, dtype=torch.long)
        
        active_mask = torch.ones((B,), dtype=torch.bool, device=DEVICE)
        ns_cycle = [1, 3, 5]

        # Bandit brain initialization for Bandit_Physics
        if self.engine_name == "Bandit_Physics":
            bandits = [UCBBandit(n_arms=2, c=2.0) for _ in range(B)]
            old_gbest_fitness = torch.full((B,), -float('inf'), device=DEVICE, dtype=torch.float16)
            arm_for_image = torch.zeros((B,), dtype=torch.long, device=DEVICE)

        with torch.no_grad():
            for t in range(self.iterations):
                if not active_mask.any():
                    break

                active_indices = torch.where(active_mask)[0]
                num_active = len(active_indices)
                
                # --- Bandit Arm Selection (Bandit_Physics Only) ---
                if self.engine_name == "Bandit_Physics":
                    act_indices_cpu = active_indices.cpu().numpy()
                    for img_i in act_indices_cpu:
                        # After 50% iterations, 80% pressure toward Delta-well tunneling (Arm 1)
                        if t > (self.iterations * 0.5) and np.random.rand() < 0.8:
                            arm = 1
                        else:
                            arm = bandits[img_i].select_arm(t)
                        arm_for_image[img_i] = arm

                cur_x = x_raw_batch[active_indices].unsqueeze(1)
                cur_p = particles[active_indices]
                cur_cand = torch.clamp(cur_x + cur_p, 0.0, 1.0)
                flat_cand = cur_cand.view(num_active * self.n_particles, 3, 224, 224)
                flat_y = y_true_batch[active_indices].unsqueeze(1).expand(num_active, self.n_particles).reshape(num_active * self.n_particles)

                # Native FP16 ViT forward pass (max_chunk = 160 balances high throughput with minimal VRAM)
                max_chunk = 160
                if len(flat_cand) <= max_chunk:
                    flat_norm = fast_norm(flat_cand)
                    flat_logits = self.model(flat_norm)
                    flat_fitness = self._margin_loss(flat_logits, flat_y)
                else:
                    flat_fitness_list = []
                    for sp in range(0, len(flat_cand), max_chunk):
                        ep = min(sp + max_chunk, len(flat_cand))
                        c_norm = fast_norm(flat_cand[sp:ep])
                        c_logits = self.model(c_norm)
                        c_fit = self._margin_loss(c_logits, flat_y[sp:ep])
                        flat_fitness_list.append(c_fit)
                    flat_fitness = torch.cat(flat_fitness_list, dim=0)

                fitness = flat_fitness.view(num_active, self.n_particles)
                queries_used[active_indices] += self.n_particles

                # Update Personal Best
                cur_pb_fit = pbest_fitness[active_indices]
                improved_pb = fitness > cur_pb_fit
                cur_pbest = pbest[active_indices]
                pbest[active_indices] = torch.where(improved_pb.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1), cur_p, cur_pbest)
                pbest_fitness[active_indices] = torch.where(improved_pb, fitness, cur_pb_fit)

                # Update Global Best
                best_fit, best_idx = fitness.max(dim=1)
                cur_gb_fit = gbest_fitness[active_indices]
                improved_gb = best_fit > cur_gb_fit
                gbest_fitness[active_indices] = torch.where(improved_gb, best_fit, cur_gb_fit)

                if improved_gb.any():
                    impr_active = active_indices[improved_gb]
                    impr_best_idx = best_idx[improved_gb]
                    gbest[impr_active] = cur_p[improved_gb, impr_best_idx].clone()

                # --- Bandit Reward Update (Bandit_Physics Only, Vectorized CPU-Transfer) ---
                if self.engine_name == "Bandit_Physics":
                    reward_weight = 1.0 + (t / self.iterations) * 5.0
                    act_indices_cpu = active_indices.cpu().numpy()
                    curr_gb_cpu = gbest_fitness[active_indices].cpu().float().numpy()
                    prev_gb_cpu = old_gbest_fitness[active_indices].cpu().float().numpy()
                    arm_cpu = arm_for_image[active_indices].cpu().numpy()

                    for idx_local, img_i in enumerate(act_indices_cpu):
                        curr_g = curr_gb_cpu[idx_local]
                        prev_g = prev_gb_cpu[idx_local]
                        improvement = max(0.0, curr_g - prev_g) if prev_g != -float('inf') else 0.0
                        success_bonus = 50.0 if curr_g > 0 else 0.0
                        reward = (improvement * reward_weight) + success_bonus
                        bandits[img_i].update(int(arm_cpu[idx_local]), reward)
                    
                    old_gbest_fitness[active_indices] = gbest_fitness[active_indices]

                # Dynamic Active-Mask Update: Images that achieved evasion exit early!
                active_mask = (gbest_fitness <= 0)
                active_indices = torch.where(active_mask)[0]
                num_active = len(active_indices)

                if num_active == 0:
                    break

                # Swarm Position Update for Active Images
                act_p = particles[active_indices]
                act_pb = pbest[active_indices]
                act_gb = gbest[active_indices].unsqueeze(1)

                # -------------------------------------------------------------
                # A. Vanilla_QPSO (100% Parity with create_delta_potential_well_qpso_dataset.py)
                # -------------------------------------------------------------
                if self.engine_name == "Vanilla_QPSO":
                    alpha = 1.0 - (t / self.iterations) * 0.5
                    mbest = act_pb.mean(dim=1, keepdim=True)
                    phi = torch.rand((num_active, self.n_particles, 3, 1, 1), device=DEVICE, dtype=torch.float16)
                    p_local = phi * act_pb + (1.0 - phi) * act_gb
                    u = torch.rand((num_active, self.n_particles, 3, 1, 1), device=DEVICE, dtype=torch.float16)
                    L = alpha * torch.abs(mbest - act_p)
                    jump = L * torch.log(1.0 / (u + 1e-5))
                    sign = torch.where(torch.rand((num_active, self.n_particles, 1, 1, 1), device=DEVICE, dtype=torch.float16) > 0.5, 1.0, -1.0)
                    particles[active_indices] = (p_local + (sign * jump)).half()

                # -------------------------------------------------------------
                # B. Laughlin_QPSO (100% Parity with create_laughlin_qpso_dataset.py)
                # -------------------------------------------------------------
                elif self.engine_name == "Laughlin_QPSO":
                    beta = 1.0 - (0.5 * t / self.iterations)
                    C = act_pb.mean(dim=1, keepdim=True)
                    n = ns_cycle[t % len(ns_cycle)]
                    xi = inv_cdf_sample(n, act_p.shape)
                    phi = torch.rand_like(act_p)
                    P = phi * act_pb + (1.0 - phi) * act_gb
                    L = (2.0 / n) * torch.abs(C - act_p)
                    sign = torch.where(torch.rand_like(act_p) < 0.5, 1.0, -1.0)
                    particles[active_indices] = (P + (sign * beta * L * xi)).half()

                # -------------------------------------------------------------
                # C. Laughlin_DE_EDA (100% Parity with create_laughlin_de_eda_qpso_dataset.py)
                # -------------------------------------------------------------
                elif self.engine_name == "Laughlin_DE_EDA":
                    r = torch.rand(1, device=DEVICE).item()
                    if r < 0.20:
                        # DE step (20% prob)
                        perm1 = torch.randperm(self.n_particles, device=DEVICE)
                        perm2 = torch.randperm(self.n_particles, device=DEVICE)
                        perm3 = torch.randperm(self.n_particles, device=DEVICE)
                        mutant = act_pb[:, perm1] + 0.5 * (act_pb[:, perm2] - act_pb[:, perm3])
                        cross_mask = torch.rand_like(act_p) < 0.7
                        particles[active_indices] = torch.where(cross_mask, mutant, act_p).half()
                    elif r < 0.30:
                        # EDA step (10% prob: 0.20 <= r < 0.30)
                        num_elites = max(1, self.n_particles // 5) # Top 8 elites (N // 5)
                        act_pb_fit = pbest_fitness[active_indices]
                        _, top_idx = torch.topk(act_pb_fit, num_elites, dim=1)
                        elites = torch.gather(act_pb, 1, top_idx.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 3, 224, 224))
                        mu = elites.mean(dim=1, keepdim=True)
                        sigma = elites.std(dim=1, keepdim=True) + 1e-6
                        particles[active_indices] = (mu + sigma * torch.randn_like(act_p)).half()
                    else:
                        # Laughlin step (70% prob: two-stage coarse-to-fine annealing)
                        beta = 1.0 - (0.5 * t / self.iterations)
                        C = act_pb.mean(dim=1, keepdim=True)
                        n_val = 3 if t > (self.iterations // 2) else 5
                        xi = inv_cdf_sample(n_val, act_p.shape)
                        phi = torch.rand_like(act_p)
                        P = phi * act_pb + (1.0 - phi) * act_gb
                        L = (2.0 / n_val) * torch.abs(C - act_p)
                        sign = torch.where(torch.rand_like(act_p) < 0.5, 1.0, -1.0)
                        particles[active_indices] = (P + (sign * beta * L * xi)).half()

                # -------------------------------------------------------------
                # D. Hybrid_Delta (100% Parity with create_hybrid_delta_potential_well_qpso_dataset.py)
                # -------------------------------------------------------------
                elif self.engine_name == "Hybrid_Delta":
                    if t % 10 == 0 and num_active > 0:
                        max_grad_img = 2
                        for sp in range(0, num_active, max_grad_img):
                            ep = min(sp + max_grad_img, num_active)
                            sub_act = active_indices[sp:ep]
                            sub_n = len(sub_act)
                            sub_cand = (x_raw_batch[sub_act].unsqueeze(1) + particles[sub_act]).view(sub_n * self.n_particles, 3, 224, 224).detach().requires_grad_(True)
                            sub_y = y_true_batch[sub_act].unsqueeze(1).expand(sub_n, self.n_particles).reshape(sub_n * self.n_particles)
                            with torch.enable_grad():
                                sub_out = self.model(fast_norm(sub_cand))
                                sub_loss = self._margin_loss(sub_out, sub_y).sum()
                                sub_loss.backward()
                            if sub_cand.grad is not None:
                                particles[sub_act] += 0.015 * sub_cand.grad.sign().view(sub_n, self.n_particles, 3, 224, 224).half()
                            del sub_cand, sub_out, sub_loss
                    
                    alpha = 0.8 * (1.0 - t / self.iterations) + 0.2
                    mbest = act_pb.mean(dim=1, keepdim=True)
                    phi = torch.rand((num_active, self.n_particles, 3, 1, 1), device=DEVICE, dtype=torch.float16)
                    p_local = phi * act_pb + (1.0 - phi) * act_gb
                    u = torch.rand((num_active, self.n_particles, 3, 1, 1), device=DEVICE, dtype=torch.float16)
                    L = alpha * torch.abs(mbest - act_p)
                    jump = L * torch.log(1.0 / (u + 1e-5))
                    sign = torch.where(torch.rand((num_active, self.n_particles, 1, 1, 1), device=DEVICE, dtype=torch.float16) > 0.5, 1.0, -1.0)
                    particles[active_indices] = (p_local + (sign * jump)).half()

                # -------------------------------------------------------------
                # E. Bandit_Physics (100% Parity with create_bandit_multi_physics_laughlin_delta_potential_dataset.py)
                # -------------------------------------------------------------
                elif self.engine_name == "Bandit_Physics":
                    r = np.random.rand()
                    if r < 0.15:
                        # DE jump: mutant = a + 0.8 * (b - c), cross_mask < 0.9
                        perm1 = torch.randperm(self.n_particles, device=DEVICE)
                        perm2 = torch.randperm(self.n_particles, device=DEVICE)
                        perm3 = torch.randperm(self.n_particles, device=DEVICE)
                        mutant = act_pb[:, perm1] + 0.8 * (act_pb[:, perm2] - act_pb[:, perm3])
                        cross_mask = torch.rand_like(act_p) < 0.9
                        particles[active_indices] = torch.where(cross_mask, mutant, act_p).half()
                    elif r < 0.25:
                        # EDA Focus: num_elites = max(2, N // 4), sigma = std + 0.01
                        num_elites = max(2, self.n_particles // 4)
                        act_pb_fit = pbest_fitness[active_indices]
                        _, top_idx = torch.topk(act_pb_fit, num_elites, dim=1)
                        elites = torch.gather(act_pb, 1, top_idx.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 3, 224, 224))
                        mu = elites.mean(dim=1, keepdim=True)
                        sigma = elites.std(dim=1, keepdim=True) + 0.01
                        particles[active_indices] = (mu + sigma * torch.randn_like(act_p)).half()
                    else:
                        # Multi-Physics Potential Update via UCB Active Arm
                        beta = 0.8 * (1.0 - t / self.iterations) + 0.2
                        mbest = act_pb.mean(dim=1, keepdim=True)
                        phi = torch.rand_like(act_p)
                        P = phi * act_pb + (1.0 - phi) * act_gb
                        sign = torch.where(torch.rand_like(act_p) < 0.5, 1.0, -1.0)

                        arm_tensor = arm_for_image[active_indices].view(num_active, 1, 1, 1, 1)
                        xi = torch.empty_like(act_p)
                        L = torch.empty_like(act_p)

                        # Arm 0: Laughlin Wavepacket Repulsion
                        arm_0_mask = (arm_tensor == 0).squeeze(-1).squeeze(-1).squeeze(-1).squeeze(-1)
                        if arm_0_mask.any():
                            idx_0 = torch.where(arm_0_mask)[0]
                            sub_p = act_p[idx_0]
                            sub_m = mbest[idx_0]
                            n_val = ns_cycle[t % len(ns_cycle)]
                            xi[idx_0] = inv_cdf_sample(n_val, sub_p.shape)
                            L[idx_0] = (2.0 / n_val) * torch.abs(sub_m - sub_p)

                        # Arm 1: Delta-well Quantum Tunneling (Double-Exponential Inverse CDF)
                        arm_1_mask = ~arm_0_mask
                        if arm_1_mask.any():
                            idx_1 = torch.where(arm_1_mask)[0]
                            sub_p = act_p[idx_1]
                            sub_m = mbest[idx_1]
                            u_delta = torch.rand_like(sub_p)
                            xi[idx_1] = torch.where(u_delta < 0.5,
                                                   torch.log(2.0 * u_delta + 1e-5),
                                                   -torch.log(2.0 * (1.0 - u_delta) + 1e-5))
                            L[idx_1] = torch.abs(sub_m - sub_p)
                            del u_delta

                        particles[active_indices] = (P + (sign * beta * L * xi)).half()
                else:
                    raise ValueError(f"Unknown swarm engine: {self.engine_name}")

                particles.clamp_(-self.epsilon, self.epsilon)

        final_adv_batch = torch.clamp(x_raw_batch + gbest, 0.0, 1.0)
        return final_adv_batch, queries_used


# ==========================================
# 7. COMPREHENSIVE CHECKPOINT & METRICS MANAGER
# ==========================================
class Benchmark20kManager:
    """
    Maintains a single comprehensive JSON file that stores:
      1. metadata (dataset path, sample count, classes, execution time)
      2. aggregate_summaries (table-ready metrics for publication)
      3. runs (per-image records with logits, probabilities, L_inf, L2, L1, queries, etc.)
    """
    def __init__(self, dataset_classes, checkpoint_file=DEFAULT_CHECKPOINT_FILE, results_csv=DEFAULT_RESULTS_FILE):
        self.classes = dataset_classes
        self.checkpoint_file = checkpoint_file
        self.results_csv = results_csv
        self.data = {
            "metadata": {
                "created_at": datetime.now().isoformat(),
                "classes": dataset_classes,
                "device": str(DEVICE)
            },
            "aggregate_summaries": {},
            "runs": {}
        }
        self.pending_writes = 0
        self.load_checkpoint()

        self.adult_idx = 0
        self.child_idx = 1
        for idx, c in enumerate(self.classes):
            if c.lower() == 'adult': self.adult_idx = idx
            elif c.lower() == 'child': self.child_idx = idx

    def load_checkpoint(self):
        if os.path.exists(self.checkpoint_file):
            try:
                with open(self.checkpoint_file, 'r') as f:
                    loaded = json.load(f)
                if "runs" in loaded:
                    self.data = loaded
                else:
                    self.data["runs"] = loaded
                print(f"📂 Loaded existing 20k checkpoint: {self.checkpoint_file} (Engines: {list(self.data['runs'].keys())})")
            except Exception as e:
                print(f"⚠️ Warning: Could not parse existing checkpoint ({e}). Starting fresh.")
        else:
            print(f"📄 Initializing new checkpoint file: {self.checkpoint_file}")

    def is_image_processed(self, engine_name, image_path):
        if engine_name not in self.data["runs"]:
            return False
        return image_path in self.data["runs"][engine_name]

    def add_batch_records(self, engine_name, records):
        if engine_name not in self.data["runs"]:
            self.data["runs"][engine_name] = {}
        for r in records:
            self.data["runs"][engine_name][r["image_path"]] = r

        self.pending_writes += len(records)
        if self.pending_writes >= 100:
            self.flush_to_disk()

    def flush_to_disk(self):
        tmp_file = f"{self.checkpoint_file}.tmp"
        with open(tmp_file, 'w') as f:
            json.dump(self.data, f, indent=2)
        os.replace(tmp_file, self.checkpoint_file)
        self.pending_writes = 0

    def calculate_and_save_aggregate_metrics(self, engine_name, results_csv=None):
        if results_csv is None:
            results_csv = self.results_csv

        if engine_name not in self.data["runs"]:
            return

        records = list(self.data["runs"][engine_name].values())
        if len(records) == 0:
            return

        y_true = np.array([r["true_label"] for r in records])
        y_clean = np.array([r["clean_pred"] for r in records])
        y_adv = np.array([r["adv_pred"] for r in records])

        clean_acc = float(np.mean(y_clean == y_true) * 100)
        adv_acc = float(np.mean(y_adv == y_true) * 100)
        fooled_mask = (y_clean == y_true) & (y_adv != y_true)
        asr = float(np.mean(fooled_mask) * 100 if np.any(y_clean == y_true) else 0.0)

        avg_linf = float(np.mean([r["l_inf_norm"] for r in records]))
        avg_l2 = float(np.mean([r["l2_norm"] for r in records]))
        avg_l1 = float(np.mean([r["l1_norm"] for r in records]))
        avg_queries = float(np.mean([r["queries_used"] for r in records]))

        class_0_mask = (y_true == self.adult_idx)
        class_1_mask = (y_true == self.child_idx)

        adult_clean_acc = float(np.mean(y_clean[class_0_mask] == self.adult_idx) * 100 if np.any(class_0_mask) else 0)
        child_clean_acc = float(np.mean(y_clean[class_1_mask] == self.child_idx) * 100 if np.any(class_1_mask) else 0)
        adult_adv_acc = float(np.mean(y_adv[class_0_mask] == self.adult_idx) * 100 if np.any(class_0_mask) else 0)
        child_adv_acc = float(np.mean(y_adv[class_1_mask] == self.child_idx) * 100 if np.any(class_1_mask) else 0)

        adult_asr = float(np.mean(fooled_mask[class_0_mask]) * 100 if np.any(y_clean[class_0_mask] == self.adult_idx) else 0)
        child_asr = float(np.mean(fooled_mask[class_1_mask]) * 100 if np.any(y_clean[class_1_mask] == self.child_idx) else 0)
        balanced_acc = float((adult_adv_acc + child_adv_acc) / 2.0)

        prec = float(precision_score(y_true, y_adv, average='binary', zero_division=0) * 100)
        rec = float(recall_score(y_true, y_adv, average='binary', zero_division=0) * 100)
        f1 = float(f1_score(y_true, y_adv, average='binary', zero_division=0) * 100)

        cm = confusion_matrix(y_true, y_adv, labels=[self.adult_idx, self.child_idx])
        tn, fp, fn, tp = [int(v) for v in (cm.ravel() if cm.size == 4 else (0, 0, 0, 0))]
        tnr = float((tn / (tn + fp) * 100) if (tn + fp) > 0 else 0.0)
        fpr = float((fp / (fp + tn) * 100) if (fp + tn) > 0 else 0.0)

        try:
            adv_probs_class_1 = [r["adv_probs"][self.child_idx] for r in records]
            auc_val = float(roc_auc_score((y_true == self.child_idx).astype(int), adv_probs_class_1) * 100)
        except Exception:
            auc_val = 0.0

        try:
            clean_flags = (y_clean == y_true).astype(np.float64)
            adv_flags = (y_adv == y_true).astype(np.float64)
            t_res = stats.ttest_rel(clean_flags, adv_flags)
            t_stat = 0.0 if np.isnan(t_res.statistic) else float(t_res.statistic)
            p_val = 1.0 if np.isnan(t_res.pvalue) else float(t_res.pvalue)
        except Exception:
            t_stat, p_val = 0.0, 1.0

        stats_dict = {
            "Engine": engine_name,
            "Total_Samples": len(records),
            "Clean_Acc_%": round(clean_acc, 2),
            "Adv_Acc_%": round(adv_acc, 2),
            "Overall_ASR_%": round(asr, 2),
            "Balanced_Adv_Acc_%": round(balanced_acc, 2),
            "Adult_Clean_Acc_%": round(adult_clean_acc, 2),
            "Child_Clean_Acc_%": round(child_clean_acc, 2),
            "Adult_ASR_%": round(adult_asr, 2),
            "Child_ASR_%": round(child_asr, 2),
            "Precision_%": round(prec, 2),
            "Recall_%": round(rec, 2),
            "F1_Score_%": round(f1, 2),
            "TNR_%": round(tnr, 2),
            "FPR_%": round(fpr, 2),
            "ROC_AUC_%": round(auc_val, 2),
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "Avg_L_inf": round(avg_linf, 4),
            "Avg_L2": round(avg_l2, 4),
            "Avg_L1": round(avg_l1, 2),
            "Avg_Queries": round(avg_queries, 1),
            "t_stat": round(t_stat, 4),
            "p_value": float(f"{p_val:.4e}")
        }

        self.data["aggregate_summaries"][engine_name] = stats_dict
        self.flush_to_disk()

        df_row = pd.DataFrame([stats_dict])
        write_header = not os.path.exists(results_csv)
        df_row.to_csv(results_csv, mode='a', header=write_header, index=False)
        print(f"  📊 Final aggregate metrics for '{engine_name}' saved to '{results_csv}' and '{self.checkpoint_file}'.")


# ==========================================
# 8. HIGH-PERFORMANCE MASTER RUNNER
# ==========================================
def run_benchmark_20k(stage="benchmark", batch_size=48, sample_count=20000, seed=42,
                      dataset_dir=SAMPLED_DATASET_PATH, source_dir=SOURCE_DATASET_PATH,
                      checkpoint_file=DEFAULT_CHECKPOINT_FILE, results_csv=DEFAULT_RESULTS_FILE,
                      compile_model=False):

    # 1. Ensure Persistent 20k Sampled Dataset
    sampled_dir, manifest_path = prepare_sampled_dataset(
        source_dir=source_dir,
        target_dir=dataset_dir,
        total_samples=sample_count,
        seed=seed
    )

    if stage == "sample_only":
        print("✅ Sample creation completed. Exiting as requested by '--stage sample_only'.")
        return

    print("\n" + "="*95)
    print(" " * 20 + "PUBLICATION-GRADE 20,000-IMAGE ViT BENCHMARK")
    print("="*95)
    print(f"Device          : {DEVICE}")
    print(f"Dataset Path    : {sampled_dir}")
    print(f"Model Path      : {MODEL_PATH}")
    print(f"Batch Size      : {batch_size} (Active Masking Enabled)")
    print(f"Target Samples  : {sample_count}")
    print(f"Stage           : {stage.upper()}")
    print(f"Checkpoint File : {checkpoint_file}")
    print(f"Results CSV     : {results_csv}")
    print(f"Torch Compile   : {'ENABLED' if compile_model else 'DISABLED'}\n")

    # Discover Dataset Images
    classes = sorted([d for d in os.listdir(sampled_dir) if os.path.isdir(os.path.join(sampled_dir, d))])
    image_list = []
    for cls_idx, cls_name in enumerate(classes):
        cls_path = os.path.join(sampled_dir, cls_name)
        for f in sorted(os.listdir(cls_path)):
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                image_list.append((os.path.join(cls_path, f), cls_idx, cls_name))

    print(f"Total Images Loaded : {len(image_list)}")
    print(f"Classes             : {classes} (0: adult, 1: child)\n")

    # Load ViT Baseline Model
    vit_raw = models.vit_b_16()
    num_features = vit_raw.heads.head.in_features
    vit_raw.heads.head = nn.Sequential(
        nn.Linear(num_features, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, 2)
    )
    vit_raw.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    vit_raw = vit_raw.half().to(DEVICE).eval()

    vit_compiled = vit_raw
    if compile_model:
        print("⚡ Compiling ViT with torch.compile(dynamic=True)...")
        vit_compiled = torch.compile(vit_raw, dynamic=True)

    print("✅ ViT Baseline Model Loaded and Ready in Native FP16.\n")

    preprocess = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])

    dataset = BenchmarkDataset(image_list, preprocess)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)

    manager = Benchmark20kManager(classes, checkpoint_file=checkpoint_file, results_csv=results_csv)

    # -------------------------------------------------------------------------
    # STAGE DEFINITION: EXACT REQUESTED ORDER
    # -------------------------------------------------------------------------
    benchmark_engines = [
        # 1. All QPSO Swarms First
        "Laughlin_QPSO",          # Primary Quantum Wavepacket Swarm
        "Laughlin_DE_EDA",        # Hybrid DE + EDA Quantum Swarm
        "Bandit_Physics",         # Physics-informed Bandit QPSO (UCB Arm 0 & 1)
        "Vanilla_QPSO",           # Classical Baseline QPSO
        "Hybrid_Delta",           # Hybrid QPSO + Batched Gradient Nudge
        
        # 2. Other Attack Algorithms
        "SUSY",                   # Super-Symmetric Autograd Baseline
        "FGSM_PGD",               # Classical Iterative PGD
        "Exceptional_Poly_Game"   # Exceptional X1-Laguerre Polynomial Adversary
    ]

    print(f"\n" + "█"*95)
    print(f"█  RUNNING 20K BENCHMARK SUITE ({len(benchmark_engines)} Engines)")
    print(f"█  Order: QPSO Swarms First -> Baseline Attacks Second")
    print("█"*95)

    for engine_name in benchmark_engines:
        print(f"\n" + "-"*95)
        print(f"🚀 STARTING ENGINE: {engine_name}")
        print("-"*95)

        adversary = OptimizedVectorizedAdversary(engine_name, model_compiled=vit_compiled, model_raw=vit_raw)
        t_start_engine = time.time()
        processed_total = 0

        run_fooled = 0
        run_adult_fooled, run_adult_correct = 0, 0
        run_child_fooled, run_child_correct = 0, 0
        run_linf, run_l2, run_l1, run_queries = [], [], [], []

        for batch_tensors, batch_labels, batch_classes, batch_paths, batch_indices in loader:
            # Filter out already processed images from checkpoint
            unprocessed_mask = [not manager.is_image_processed(engine_name, p) for p in batch_paths]
            if not any(unprocessed_mask):
                continue

            idx_filter = [i for i, m in enumerate(unprocessed_mask) if m]
            x_raw_batch = batch_tensors[idx_filter].half().to(DEVICE, non_blocking=True)
            y_true_batch = batch_labels[idx_filter].to(DEVICE, non_blocking=True)
            cur_paths = [batch_paths[i] for i in idx_filter]
            cur_classes = [batch_classes[i] for i in idx_filter]
            cur_global_indices = [batch_indices[i].item() for i in idx_filter]
            cur_B = x_raw_batch.size(0)

            t0 = time.time()

            # 1. Clean Predictions & Probabilities (Native FP16)
            with torch.no_grad():
                clean_norm = fast_norm(x_raw_batch)
                clean_logits = vit_compiled(clean_norm)
                clean_probs = F.softmax(clean_logits, dim=1)
                clean_preds = clean_logits.argmax(dim=1)
                clean_correct_mask = (clean_preds == y_true_batch)

            # 2. Attack Batch (Active Masking Enabled)
            adv_raw_batch, queries_batch = adversary.attack_batch(x_raw_batch, y_true_batch)

            # 3. Adversarial Predictions & Probabilities (Native FP16)
            with torch.no_grad():
                adv_norm = fast_norm(adv_raw_batch)
                adv_logits = vit_compiled(adv_norm)
                adv_probs = F.softmax(adv_logits, dim=1)
                adv_preds = adv_logits.argmax(dim=1)
                adv_correct_mask = (adv_preds == y_true_batch)

            # 4. Deltas and Norms (L_inf, L2, L1)
            deltas = (adv_raw_batch - x_raw_batch).detach()
            l_inf_batch = deltas.abs().view(cur_B, -1).max(dim=1)[0].cpu().numpy()
            l2_batch = torch.norm(deltas.view(cur_B, -1), p=2, dim=1).cpu().numpy()
            l1_batch = torch.norm(deltas.view(cur_B, -1), p=1, dim=1).cpu().numpy()

            exec_time_per_img = ((time.time() - t0) * 1000) / cur_B

            # 5. Build Comprehensive Sample Records
            batch_records = []
            for b in range(cur_B):
                is_clean = bool(clean_correct_mask[b].item())
                is_adv = bool(adv_correct_mask[b].item())
                is_f = bool(is_clean and (not is_adv))
                lbl = int(y_true_batch[b].item())

                r = {
                    "image_index": cur_global_indices[b],
                    "image_path": cur_paths[b],
                    "filename": os.path.basename(cur_paths[b]),
                    "true_label": lbl,
                    "class_name": cur_classes[b],
                    "clean_pred": int(clean_preds[b].item()),
                    "adv_pred": int(adv_preds[b].item()),
                    "clean_logits": [round(v, 4) for v in clean_logits[b].cpu().tolist()],
                    "adv_logits": [round(v, 4) for v in adv_logits[b].cpu().tolist()],
                    "clean_probs": [round(v, 4) for v in clean_probs[b].cpu().tolist()],
                    "adv_probs": [round(v, 4) for v in adv_probs[b].cpu().tolist()],
                    "is_clean_correct": is_clean,
                    "is_adv_correct": is_adv,
                    "is_fooled": is_f,
                    "l_inf_norm": float(l_inf_batch[b]),
                    "l2_norm": float(l2_batch[b]),
                    "l1_norm": float(l1_batch[b]),
                    "queries_used": float(queries_batch[b].item()),
                    "execution_time_ms": round(exec_time_per_img, 2),
                    "timestamp": datetime.now().isoformat()
                }
                batch_records.append(r)

                if is_clean:
                    if lbl == manager.adult_idx:
                        run_adult_correct += 1
                        if is_f:
                            run_adult_fooled += 1
                    else:
                        run_child_correct += 1
                        if is_f:
                            run_child_fooled += 1
                    if is_f:
                        run_fooled += 1

                run_linf.append(l_inf_batch[b])
                run_l2.append(l2_batch[b])
                run_l1.append(l1_batch[b])
                run_queries.append(queries_batch[b].item())

            manager.add_batch_records(engine_name, batch_records)
            processed_total += cur_B

            # TELEMETRY LOG (Every 50 images or at end)
            if processed_total % 50 < cur_B or processed_total >= len(image_list):
                elapsed_sec = time.time() - t_start_engine
                speed = processed_total / elapsed_sec if elapsed_sec > 0 else 0
                remaining_imgs = len(image_list) - processed_total
                eta_sec = remaining_imgs / speed if speed > 0 else 0

                total_correct = run_adult_correct + run_child_correct
                asr_overall = (run_fooled / total_correct * 100) if total_correct > 0 else 0
                asr_adult = (run_adult_fooled / run_adult_correct * 100) if run_adult_correct > 0 else 0
                asr_child = (run_child_fooled / run_child_correct * 100) if run_child_correct > 0 else 0

                print(f"\n[{engine_name}] Progress: [ {processed_total} / {len(image_list)} ] ( {(processed_total/len(image_list))*100:.2f}% )")
                print(f"  ⏱️ Time Elapsed    : {elapsed_sec/60:.1f}m | ETA: {eta_sec/3600:.2f}h | Speed: {speed:.2f} img/sec 🚀")
                print(f"  🎯 Overall ASR     : {asr_overall:.2f}% | Avg Queries: {np.mean(run_queries):.1f}")
                print(f"  👥 Class ASR       : Adult: {asr_adult:.2f}% | Child: {asr_child:.2f}%")
                print(f"  📐 Perturbations   : Avg L_inf: {np.mean(run_linf):.4f} | Avg L2: {np.mean(run_l2):.4f} | Avg L1: {np.mean(run_l1):.2f}")

        manager.calculate_and_save_aggregate_metrics(engine_name, results_csv=results_csv)
        gc.collect()
        torch.cuda.empty_cache()

    print("\n" + "="*95)
    print("✅ 20K BENCHMARK COMPLETE.")
    print(f"Comprehensive Raw Data & Summaries saved to: {checkpoint_file}")
    print(f"Aggregate Publication Metrics saved to    : {results_csv}")
    print("="*95)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Publication-Grade 20,000-Image ViT Benchmark Suite")
    parser.add_argument("--stage", type=str, default="benchmark", choices=["benchmark", "sample_only"], help="Execution stage")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size of images to attack concurrently (default: 16)")
    parser.add_argument("--samples", type=int, default=20000, help="Number of images in persistent sample (default: 20000)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed for sampling (default: 42)")
    parser.add_argument("--source_dir", type=str, default=SOURCE_DATASET_PATH, help="Original full dataset path")
    parser.add_argument("--dataset_dir", type=str, default=SAMPLED_DATASET_PATH, help="Persistent sampled dataset directory")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT_FILE, help="Path to JSON checkpoint file")
    parser.add_argument("--results", type=str, default=DEFAULT_RESULTS_FILE, help="Path to CSV results file")
    parser.add_argument("--compile", action="store_true", help="Enable PyTorch 2.0 Triton FlashAttention kernel compilation")
    args = parser.parse_args()

    run_benchmark_20k(
        stage=args.stage,
        batch_size=args.batch_size,
        sample_count=args.samples,
        seed=args.seed,
        dataset_dir=args.dataset_dir,
        source_dir=args.source_dir,
        checkpoint_file=args.checkpoint,
        results_csv=args.results,
        compile_model=args.compile
    )
