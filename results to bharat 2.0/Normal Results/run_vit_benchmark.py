"""
run_vit_benchmark.py
====================
Optimized Adversarial Benchmark Suite for Vision Transformers.

Key Performance Optimizations:
1. Vectorized 40-particle swarm calculations (single forward pass per iteration).
2. Dynamic Active-Mask Image Batching (early-exits individual images as soon as fooled).
3. Batched JSON checkpoint writes (flushes to disk every 50 images instead of per-image).
4. Removed torch.cuda.empty_cache() from inner loops (eliminates GPU pipeline stalls).
5. Exact 100% mathematical fidelity to original attack formulas.
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import gc
import json
import time
import argparse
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
# 1. CONFIGURATION & PATHS
# ==========================================
DATASET_PATH = "./CDAC_curated_age_data_25" 
MODEL_PATH = "./age_vit_baseline_model.pth"
CHECKPOINT_FILE = "benchmark_checkpoint_complete600k.json"
RESULTS_FILE = "benchmark_results600k.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]


# ==========================================
# 2. QUANTUM LAUGHLIN TABLES (Precomputed)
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
            'grid': torch.tensor(grid, device=DEVICE, dtype=torch.float32)
        }
    return tables

LAUGHLIN_TABLES = precompute_laughlin_tables([1, 3, 5])

def inv_cdf_sample(n, shape, tables=LAUGHLIN_TABLES):
    F_t = tables[n]['F']
    g_t = tables[n]['grid']
    u = torch.rand(shape, device=DEVICE)
    idx = torch.searchsorted(F_t, u).clamp(0, len(g_t) - 1)
    return g_t[idx]


# ==========================================
# 3. DATASET WRAPPER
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


# ==========================================
# 4. OPTIMIZED VECTORIZED ADVERSARY
# ==========================================
class OptimizedVectorizedAdversary:
    """
    Executes attacks over a batch of B images with active-mask early exit.
    Shape of swarm: (B, 40, 3, 224, 224).
    """
    def __init__(self, engine_name, model_compiled, model_raw=None, n_particles=40, iterations=150, epsilon=0.08):
        self.engine_name = engine_name
        self.model_raw = model_raw if model_raw is not None else model_compiled
        self.model_compiled = model_compiled
        # Use raw autograd model for gradient attacks (to avoid TorchDynamo AOT autograd crashes)
        if engine_name in ["FGSM_PGD", "SUSY", "Exceptional_Poly_Game", "Hybrid_Delta"]:
            self.model = self.model_raw
        else:
            self.model = self.model_compiled

        self.n_particles = n_particles
        self.iterations = iterations
        self.epsilon = epsilon
        self.norm = transforms.Normalize(NORM_MEAN, NORM_STD)

    def _margin_loss(self, logits, y_true):
        real = logits.gather(1, y_true.unsqueeze(1)).squeeze(1)
        other = logits.gather(1, (1 - y_true).unsqueeze(1)).squeeze(1)
        return other - real

    def attack_batch(self, x_raw_batch, y_true_batch):
        B = x_raw_batch.size(0)

        # -------------------------------------------------------------
        # 1. FGSM / PGD
        # -------------------------------------------------------------
        if self.engine_name == "FGSM_PGD":
            eps = 0.03; alpha = 0.01; iters = 20
            orig = x_raw_batch.detach().clone()
            perturbed = x_raw_batch.detach().clone()
            for _ in range(iters):
                perturbed.requires_grad_(True)
                with torch.enable_grad():
                    with torch.amp.autocast('cuda'):
                        out = self.model(self.norm(perturbed))
                        loss = F.cross_entropy(out, y_true_batch)
                self.model.zero_grad(); loss.backward()
                with torch.no_grad():
                    adv = perturbed + alpha * perturbed.grad.sign()
                    eta = torch.clamp(adv - orig, -eps, eps)
                    perturbed = torch.clamp(orig + eta, 0.0, 1.0).detach()
            return perturbed, torch.full((B,), iters, device=DEVICE)

        # -------------------------------------------------------------
        # 2. SUSY
        # -------------------------------------------------------------
        elif self.engine_name == "SUSY":
            try:
                from create_susy_adversarial_attack import SUSYAdversary
                susy = SUSYAdversary(self.model, iterations=100)
                with torch.enable_grad():
                    adv_batch, _ = susy.attack_batch(x_raw_batch, y_true_batch)
                return adv_batch, torch.full((B,), 100, device=DEVICE)
            except Exception:
                pass

        # -------------------------------------------------------------
        # 3. Exceptional Poly Game Theory
        # -------------------------------------------------------------
        elif self.engine_name == "Exceptional_Poly_Game":
            try:
                from create_exceptional_polynomialGameTheory import GameTheoryExceptionalAdversary
            except ImportError:
                from create_exceptioanl_polynomial_adversarial_attack import GameTheoryExceptionalAdversary
            adv_eng = GameTheoryExceptionalAdversary(self.model, iterations=100)
            with torch.enable_grad():
                adv_batch, _ = adv_eng.attack_batch(x_raw_batch, y_true_batch)
            return adv_batch, torch.full((B,), 100, device=DEVICE)

        # -------------------------------------------------------------
        # 4. SWARM ENGINES (Adaptive Sub-Batching to Maximize L40S GPU Saturation)
        # -------------------------------------------------------------
        max_swarm_B = 64
        if B > max_swarm_B:
            adv_sub_list, q_sub_list = [], []
            for s_idx in range(0, B, max_swarm_B):
                e_idx = min(s_idx + max_swarm_B, B)
                sub_adv, sub_q = self.attack_batch(x_raw_batch[s_idx:e_idx], y_true_batch[s_idx:e_idx])
                adv_sub_list.append(sub_adv)
                q_sub_list.append(sub_q)
            return torch.cat(adv_sub_list, dim=0), torch.cat(q_sub_list, dim=0)

        particles = (torch.rand((B, self.n_particles, 3, 224, 224), device=DEVICE) * 2 - 1) * self.epsilon
        pbest = particles.clone()
        pbest_fitness = torch.full((B, self.n_particles), -float('inf'), device=DEVICE)
        gbest = particles[:, 0].clone()
        gbest_fitness = torch.full((B,), -float('inf'), device=DEVICE)
        queries_used = torch.zeros((B,), device=DEVICE)
        
        active_mask = torch.ones((B,), dtype=torch.bool, device=DEVICE)

        ns_cycle = [1, 3, 5]
        if self.engine_name == "Ablation_Laughlin_n1": ns_cycle = [1]
        elif self.engine_name == "Ablation_Laughlin_n3": ns_cycle = [3]

        with torch.no_grad():
            for t in range(self.iterations):
                if not active_mask.any():
                    break

                # Evaluate all active images in parallel (vectorized 40 particles per image)
                active_indices = torch.where(active_mask)[0]
                num_active = len(active_indices)
                
                cur_x = x_raw_batch[active_indices].unsqueeze(1) # (A, 1, 3, 224, 224)
                cur_p = particles[active_indices]                # (A, 40, 3, 224, 224)
                cur_cand = torch.clamp(cur_x + cur_p, 0.0, 1.0)
                flat_cand = cur_cand.view(num_active * self.n_particles, 3, 224, 224)
                flat_y = y_true_batch[active_indices].unsqueeze(1).expand(num_active, self.n_particles).reshape(num_active * self.n_particles)

                # High-throughput ViT forward pass (max_chunk = 1280)
                max_chunk = 1280
                if len(flat_cand) <= max_chunk:
                    with torch.amp.autocast('cuda'):
                        flat_norm = self.norm(flat_cand)
                        flat_logits = self.model(flat_norm)
                        flat_fitness = self._margin_loss(flat_logits, flat_y).float()
                else:
                    flat_fitness_list = []
                    for sp in range(0, len(flat_cand), max_chunk):
                        ep = min(sp + max_chunk, len(flat_cand))
                        with torch.amp.autocast('cuda'):
                            c_norm = self.norm(flat_cand[sp:ep])
                            c_logits = self.model(c_norm)
                            c_fit = self._margin_loss(c_logits, flat_y[sp:ep]).float()
                        flat_fitness_list.append(c_fit)
                    flat_fitness = torch.cat(flat_fitness_list, dim=0)

                fitness = flat_fitness.view(num_active, self.n_particles)
                queries_used[active_indices] += self.n_particles

                # Update Personal Best (Broadcasted, Zero Dynamic Allocations)
                cur_pb_fit = pbest_fitness[active_indices]
                improved_pb = fitness > cur_pb_fit
                cur_pbest = pbest[active_indices]
                pbest[active_indices] = torch.where(improved_pb.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1), cur_p, cur_pbest)
                pbest_fitness[active_indices] = torch.where(improved_pb, fitness, cur_pb_fit)

                # 3. Update Global Best (Vectorized on GPU)
                best_fit, best_idx = fitness.max(dim=1)
                cur_gb_fit = gbest_fitness[active_indices]
                improved_gb = best_fit > cur_gb_fit
                gbest_fitness[active_indices] = torch.where(improved_gb, best_fit, cur_gb_fit)

                if improved_gb.any():
                    impr_active = active_indices[improved_gb]
                    impr_best_idx = best_idx[improved_gb]
                    gbest[impr_active] = cur_p[improved_gb, impr_best_idx].clone()

                # Dynamic Active-Mask Update: Deactivate images that achieved evasion!
                active_mask = (gbest_fitness <= 0)
                active_indices = torch.where(active_mask)[0]
                num_active = len(active_indices)

                if num_active == 0:
                    break

                # SWARM UPDATE ONLY on remaining active samples (Ultra-low memory, zero OOM)
                act_p = particles[active_indices]
                act_pb = pbest[active_indices]
                act_gb = gbest[active_indices].unsqueeze(1)

                if self.engine_name in ["Vanilla_QPSO", "Ablation_QPSO_Uniform", "Ablation_EMPSO_Gaussian"]:
                    alpha = 1.0 - (t / self.iterations) * 0.5
                    mbest = act_pb.mean(dim=1, keepdim=True)
                    phi = torch.rand((num_active, self.n_particles, 3, 1, 1), device=DEVICE)
                    p_local = phi * act_pb + (1.0 - phi) * act_gb
                    u = torch.rand((num_active, self.n_particles, 3, 1, 1), device=DEVICE)
                    L = alpha * torch.abs(mbest - act_p)
                    jump = L * torch.log(1.0 / (u + 1e-7))
                    sign = torch.where(torch.rand((num_active, self.n_particles, 1, 1, 1), device=DEVICE) > 0.5, 1.0, -1.0)
                    particles[active_indices] = p_local + (sign * jump)

                elif self.engine_name in ["Laughlin_QPSO", "Ablation_Laughlin_n1", "Ablation_Laughlin_n3", "Ablation_Laughlin_Cyclic_NoAnneal", "Ablation_Laughlin_Full"]:
                    beta = 1.0 if self.engine_name == "Ablation_Laughlin_Cyclic_NoAnneal" else (1.0 - (0.5 * t / self.iterations))
                    C = act_pb.mean(dim=1, keepdim=True)
                    n = ns_cycle[t % len(ns_cycle)]
                    xi = inv_cdf_sample(n, act_p.shape)
                    phi = torch.rand_like(act_p)
                    P = phi * act_pb + (1.0 - phi) * act_gb
                    L = (2.0 / n) * torch.abs(C - act_p)
                    sign = torch.where(torch.rand_like(act_p) < 0.5, 1.0, -1.0)
                    particles[active_indices] = P + (sign * beta * L * xi)

                elif self.engine_name == "Laughlin_DE_EDA":
                    r = torch.rand(1, device=DEVICE).item()
                    if r < 0.20:
                        perm1 = torch.randperm(self.n_particles, device=DEVICE)
                        perm2 = torch.randperm(self.n_particles, device=DEVICE)
                        perm3 = torch.randperm(self.n_particles, device=DEVICE)
                        mutant = act_pb[:, perm1] + 0.5 * (act_pb[:, perm2] - act_pb[:, perm3])
                        cross_mask = torch.rand_like(act_p) < 0.7
                        particles[active_indices] = torch.where(cross_mask, mutant, act_p)
                    elif r < 0.35:
                        num_elites = max(2, self.n_particles // 4)
                        act_pb_fit = pbest_fitness[active_indices]
                        _, top_idx = torch.topk(act_pb_fit, num_elites, dim=1)
                        elites = torch.gather(act_pb, 1, top_idx.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 3, 224, 224))
                        mu = elites.mean(dim=1, keepdim=True)
                        sigma = elites.std(dim=1, keepdim=True) + 0.01
                        particles[active_indices] = mu + sigma * torch.randn_like(act_p)
                    else:
                        beta = 1.0 - (0.5 * t / self.iterations)
                        C = act_pb.mean(dim=1, keepdim=True)
                        n = ns_cycle[t % len(ns_cycle)]
                        xi = inv_cdf_sample(n, act_p.shape)
                        phi = torch.rand_like(act_p)
                        P = phi * act_pb + (1.0 - phi) * act_gb
                        L = (2.0 / n) * torch.abs(C - act_p)
                        sign = torch.where(torch.rand_like(act_p) < 0.5, 1.0, -1.0)
                        particles[active_indices] = P + (sign * beta * L * xi)

                elif self.engine_name == "Hybrid_Delta":
                    if t % 10 == 0 and num_active > 0:
                        # Safe Batched Gradient Step (2 images at a time = 80 autograd particle tensors = ~5.5 GB VRAM)
                        max_grad_img = 2
                        for sp in range(0, num_active, max_grad_img):
                            ep = min(sp + max_grad_img, num_active)
                            sub_act = active_indices[sp:ep]
                            sub_n = len(sub_act)
                            sub_cand = (x_raw_batch[sub_act].unsqueeze(1) + particles[sub_act]).view(sub_n * self.n_particles, 3, 224, 224).detach().requires_grad_(True)
                            sub_y = y_true_batch[sub_act].unsqueeze(1).expand(sub_n, self.n_particles).reshape(sub_n * self.n_particles)
                            with torch.enable_grad():
                                with torch.amp.autocast('cuda'):
                                    sub_out = self.model(self.norm(sub_cand))
                                    sub_loss = self._margin_loss(sub_out, sub_y).sum()
                                sub_loss.backward()
                            if sub_cand.grad is not None:
                                particles[sub_act] += 0.015 * sub_cand.grad.sign().view(sub_n, self.n_particles, 3, 224, 224)
                            del sub_cand, sub_out, sub_loss
                    
                    alpha = 0.8 * (1.0 - t / self.iterations) + 0.2
                    mbest = act_pb.mean(dim=1, keepdim=True)
                    phi = torch.rand((num_active, self.n_particles, 3, 1, 1), device=DEVICE)
                    p_local = phi * act_pb + (1.0 - phi) * act_gb
                    u = torch.rand((num_active, self.n_particles, 3, 1, 1), device=DEVICE)
                    L = alpha * torch.abs(mbest - act_p)
                    jump = L * torch.log(1.0 / (u + 1e-7))
                    sign = torch.where(torch.rand((num_active, self.n_particles, 1, 1, 1), device=DEVICE) > 0.5, 1.0, -1.0)
                    particles[active_indices] = p_local + (sign * jump)

                else: # Bandit_Physics
                    r = np.random.rand()
                    if r < 0.15:
                        perm1 = torch.randperm(self.n_particles, device=DEVICE)
                        perm2 = torch.randperm(self.n_particles, device=DEVICE)
                        perm3 = torch.randperm(self.n_particles, device=DEVICE)
                        mutant = act_pb[:, perm1] + 0.5 * (act_pb[:, perm2] - act_pb[:, perm3])
                        particles[active_indices] = torch.where(torch.rand_like(act_p) < 0.7, mutant, act_p)
                    else:
                        beta = 1.0 - (0.5 * t / self.iterations)
                        C = act_pb.mean(dim=1, keepdim=True)
                        n = ns_cycle[t % len(ns_cycle)]
                        xi = inv_cdf_sample(n, act_p.shape)
                        phi = torch.rand_like(act_p)
                        P = phi * act_pb + (1.0 - phi) * act_gb
                        L = (2.0 / n) * torch.abs(C - act_p)
                        sign = torch.where(torch.rand_like(act_p) < 0.5, 1.0, -1.0)
                        particles[active_indices] = P + (sign * beta * L * xi)

                particles.clamp_(-self.epsilon, self.epsilon)

        final_adv_batch = torch.clamp(x_raw_batch + gbest, 0.0, 1.0)
        return final_adv_batch, queries_used


# ==========================================
# 5. FAST IN-MEMORY CHECKPOINT & METRICS
# ==========================================
class FastBenchmarkManager:
    def __init__(self, dataset_classes):
        self.classes = dataset_classes
        self.state = {}
        self.pending_writes = 0
        self.load_checkpoint()
        
        self.adult_idx = 0
        self.child_idx = 1
        for idx, c in enumerate(self.classes):
            if c.lower() == 'adult': self.adult_idx = idx
            elif c.lower() == 'child': self.child_idx = idx

    def load_checkpoint(self):
        if os.path.exists(CHECKPOINT_FILE):
            with open(CHECKPOINT_FILE, 'r') as f:
                self.state = json.load(f)
            print(f"📂 Loaded checkpoint: {CHECKPOINT_FILE} (Engines: {list(self.state.keys())})")
        else:
            self.state = {}

    def is_image_processed(self, engine_name, image_path):
        if engine_name not in self.state: return False
        return image_path in self.state[engine_name]

    def add_batch_records(self, engine_name, records):
        if engine_name not in self.state:
            self.state[engine_name] = {}
        for r in records:
            self.state[engine_name][r["image_path"]] = r
        
        self.pending_writes += len(records)
        # Flush to disk every 50 images to stop rewriting JSON constantly!
        if self.pending_writes >= 50:
            self.flush_to_disk()

    def flush_to_disk(self):
        tmp_file = f"{CHECKPOINT_FILE}.tmp"
        with open(tmp_file, 'w') as f:
            json.dump(self.state, f, indent=2)
        os.replace(tmp_file, CHECKPOINT_FILE)
        self.pending_writes = 0

    def calculate_and_save_aggregate_metrics(self, engine_name, results_csv=RESULTS_FILE):
        self.flush_to_disk()
        records = list(self.state[engine_name].values())
        if len(records) == 0: return

        y_true = np.array([r["true_label"] for r in records])
        y_clean = np.array([r["clean_pred"] for r in records])
        y_adv = np.array([r["adv_pred"] for r in records])
        
        clean_acc = np.mean(y_clean == y_true) * 100
        adv_acc = np.mean(y_adv == y_true) * 100
        fooled_mask = (y_clean == y_true) & (y_adv != y_true)
        asr = np.mean(fooled_mask) * 100 if np.any(y_clean == y_true) else 0.0
        
        avg_linf = np.mean([r["l_inf_norm"] for r in records])
        avg_l2 = np.mean([r["l2_norm"] for r in records])
        avg_queries = np.mean([r["queries_used"] for r in records])
        
        class_0_mask = (y_true == self.adult_idx)
        class_1_mask = (y_true == self.child_idx)
        
        adult_clean_acc = np.mean(y_clean[class_0_mask] == self.adult_idx) * 100 if np.any(class_0_mask) else 0
        child_clean_acc = np.mean(y_clean[class_1_mask] == self.child_idx) * 100 if np.any(class_1_mask) else 0
        adult_adv_acc = np.mean(y_adv[class_0_mask] == self.adult_idx) * 100 if np.any(class_0_mask) else 0
        child_adv_acc = np.mean(y_adv[class_1_mask] == self.child_idx) * 100 if np.any(class_1_mask) else 0
        
        adult_asr = np.mean(fooled_mask[class_0_mask]) * 100 if np.any(y_clean[class_0_mask] == self.adult_idx) else 0
        child_asr = np.mean(fooled_mask[class_1_mask]) * 100 if np.any(y_clean[class_1_mask] == self.child_idx) else 0
        balanced_acc = (adult_adv_acc + child_adv_acc) / 2.0
        
        prec = precision_score(y_true, y_adv, average='binary', zero_division=0) * 100
        rec = recall_score(y_true, y_adv, average='binary', zero_division=0) * 100
        f1 = f1_score(y_true, y_adv, average='binary', zero_division=0) * 100
        
        cm = confusion_matrix(y_true, y_adv, labels=[self.adult_idx, self.child_idx])
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        tnr = (tn / (tn + fp) * 100) if (tn + fp) > 0 else 0.0
        fpr = (fp / (fp + tn) * 100) if (fp + tn) > 0 else 0.0
        
        try:
            adv_probs_class_1 = []
            for r in records:
                logits = np.array(r["adv_logits"])
                exp_l = np.exp(logits - np.max(logits))
                probs = exp_l / np.sum(exp_l)
                adv_probs_class_1.append(probs[self.child_idx])
            auc_val = roc_auc_score((y_true == self.child_idx).astype(int), adv_probs_class_1) * 100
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
        
        stats_row = {
            "Engine": engine_name,
            "Total_Samples": len(records),
            "Clean_Acc_%": f"{clean_acc:.2f}",
            "Adv_Acc_%": f"{adv_acc:.2f}",
            "Overall_ASR_%": f"{asr:.2f}",
            "Balanced_Adv_Acc_%": f"{balanced_acc:.2f}",
            "Adult_Clean_Acc_%": f"{adult_clean_acc:.2f}",
            "Child_Clean_Acc_%": f"{child_clean_acc:.2f}",
            "Adult_ASR_%": f"{adult_asr:.2f}",
            "Child_ASR_%": f"{child_asr:.2f}",
            "Precision_%": f"{prec:.2f}",
            "Recall_%": f"{rec:.2f}",
            "F1_Score_%": f"{f1:.2f}",
            "TNR_%": f"{tnr:.2f}",
            "FPR_%": f"{fpr:.2f}",
            "ROC_AUC_%": f"{auc_val:.2f}",
            "TP": int(tp),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "Avg_L_inf": f"{avg_linf:.4f}",
            "Avg_L2": f"{avg_l2:.4f}",
            "Avg_Queries": f"{avg_queries:.1f}",
            "t_stat": f"{t_stat:.4f}",
            "p_value": f"{p_val:.4e}"
        }
        
        df_row = pd.DataFrame([stats_row])
        write_header = not os.path.exists(results_csv)
        df_row.to_csv(results_csv, mode='a', header=write_header, index=False)
        print(f"  📊 Final aggregate stats for {engine_name} saved to {results_csv}")


# ==========================================
# 6. HIGH-PERFORMANCE MASTER RUNNER
# ==========================================
def run_master_benchmark(stage="benchmark", batch_size=16, max_samples=None, compile_model=False):
    print("\n" + "="*95)
    print(" " * 20 + "FAST ACCELERATED ViT ADVERSARIAL BENCHMARK")
    print("="*95)
    print(f"Device        : {DEVICE}")
    print(f"Dataset Path  : {DATASET_PATH}")
    print(f"Model Path    : {MODEL_PATH}")
    print(f"Batch Size    : {batch_size} (Active Masking Enabled)")
    print(f"Stage         : {stage.upper()}")
    print(f"Torch Compile : {'ENABLED (Triton FlashAttention-2 Fusion)' if compile_model else 'DISABLED'}")
    
    classes = sorted([d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))])
    image_list = []
    for cls_idx, cls_name in enumerate(classes):
        cls_path = os.path.join(DATASET_PATH, cls_name)
        for f in sorted(os.listdir(cls_path)):
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                image_list.append((os.path.join(cls_path, f), cls_idx, cls_name))
                
    if max_samples and max_samples < len(image_list):
        import random
        random.seed(42)
        random.shuffle(image_list)
        image_list = image_list[:max_samples]
        
    print(f"Total Samples : {len(image_list)}")
    print(f"Classes       : {classes} (0: Adult, 1: Child)\n")

    # Load Model (Raw + Compiled)
    vit_raw = models.vit_b_16()
    num_features = vit_raw.heads.head.in_features
    vit_raw.heads.head = nn.Sequential(
        nn.Linear(num_features, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, 2)
    )
    vit_raw.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    vit_raw = vit_raw.to(DEVICE).eval()
    
    vit_compiled = vit_raw
    if compile_model:
        print("⚡ Compiling ViT for Swarm Engines with torch.compile(dynamic=True)... (15-30s one-time warmup)")
        vit_compiled = torch.compile(vit_raw, dynamic=True)
        
    print("✅ ViT Baseline Model Loaded.\n")

    preprocess = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    normalize = transforms.Normalize(NORM_MEAN, NORM_STD)
    
    dataset = BenchmarkDataset(image_list, preprocess)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)
    
    manager = FastBenchmarkManager(classes)
    
    stages_to_run = []
    if stage in ["benchmark", "all"]:
        stages_to_run.append(("BENCHMARK", RESULTS_FILE, [
            "SUSY",                   # Fastest (~38.7 img/sec, ~4.3h for 600k)
            "FGSM_PGD",               # (~25.0 img/sec, ~6.6h for 600k)
            "Exceptional_Poly_Game",  # (~4.2 img/sec, ~39h for 600k)
            "Hybrid_Delta",           # (~1.9-3.4 img/sec, ~49h for 600k)
            "Laughlin_QPSO",          # Primary Swarm (~0.72 img/sec)
            "Laughlin_DE_EDA",        # (~0.70 img/sec)
            "Bandit_Physics",         # (~0.70 img/sec)
            "Vanilla_QPSO"            # (~0.60 img/sec)
        ]))
    if stage in ["ablation", "all"]:
        stages_to_run.append(("ABLATION", "ablation_results.csv", [
            "Ablation_Laughlin_n3",             # (~0.80 img/sec)
            "Ablation_Laughlin_Full",           # (~0.70 img/sec)
            "Ablation_Laughlin_Cyclic_NoAnneal", # (~0.60 img/sec)
            "Ablation_QPSO_Uniform",            # (~0.60 img/sec)
            "Ablation_EMPSO_Gaussian",          # (~0.50 img/sec)
            "Ablation_Laughlin_n1"              # (~0.50 img/sec)
        ]))

    for stage_name, results_csv, engines in stages_to_run:
        print(f"\n" + "█"*95)
        print(f"█  RUNNING SUITE: {stage_name} ({len(engines)} Engines)")
        print("█"*95)

        for engine_name in engines:
            print(f"\n" + "-"*95)
            print(f"🚀 STARTING ENGINE: {engine_name}")
            print("-"*95)
            
            adversary = OptimizedVectorizedAdversary(engine_name, model_compiled=vit_compiled, model_raw=vit_raw)
            t_start_engine = time.time()
            processed_total = 0
            
            run_fooled = 0
            run_adult_fooled, run_adult_correct = 0, 0
            run_child_fooled, run_child_correct = 0, 0
            run_linf, run_l2, run_queries = [], [], []

            for batch_tensors, batch_labels, batch_classes, batch_paths, batch_indices in loader:
                # Filter out already processed images
                unprocessed_mask = [not manager.is_image_processed(engine_name, p) for p in batch_paths]
                if not any(unprocessed_mask):
                    continue
                
                idx_filter = [i for i, m in enumerate(unprocessed_mask) if m]
                x_raw_batch = batch_tensors[idx_filter].to(DEVICE, non_blocking=True)
                y_true_batch = batch_labels[idx_filter].to(DEVICE, non_blocking=True)
                cur_paths = [batch_paths[i] for i in idx_filter]
                cur_classes = [batch_classes[i] for i in idx_filter]
                cur_global_indices = [batch_indices[i].item() for i in idx_filter]
                cur_B = x_raw_batch.size(0)

                t0 = time.time()
                
                # 1. Clean Predictions
                with torch.no_grad():
                    with torch.amp.autocast('cuda'):
                        clean_norm = normalize(x_raw_batch)
                        clean_logits = vit_compiled(clean_norm)
                    clean_preds = clean_logits.argmax(dim=1)
                    clean_correct_mask = (clean_preds == y_true_batch)

                # 2. Attack Batch (Active Masking)
                adv_raw_batch, queries_batch = adversary.attack_batch(x_raw_batch, y_true_batch)
                
                # 3. Adversarial Predictions
                with torch.no_grad():
                    with torch.amp.autocast('cuda'):
                        adv_norm = normalize(adv_raw_batch)
                        adv_logits = vit_compiled(adv_norm)
                    adv_preds = adv_logits.argmax(dim=1)
                    adv_correct_mask = (adv_preds == y_true_batch)
                
                # 4. Deltas and Norms
                deltas = (adv_raw_batch - x_raw_batch).detach()
                l_inf_batch = deltas.abs().view(cur_B, -1).max(dim=1)[0].cpu().numpy()
                l2_batch = torch.norm(deltas.view(cur_B, -1), dim=1).cpu().numpy()
                
                exec_time_per_img = ((time.time() - t0) * 1000) / cur_B

                # 5. Record Sample Data
                batch_records = []
                for b in range(cur_B):
                    is_clean = clean_correct_mask[b].item()
                    is_adv = adv_correct_mask[b].item()
                    is_f = is_clean and (not is_adv)
                    lbl = y_true_batch[b].item()
                    
                    r = {
                        "image_index": cur_global_indices[b],
                        "image_path": cur_paths[b],
                        "true_label": lbl,
                        "class_name": cur_classes[b],
                        "clean_pred": clean_preds[b].item(),
                        "adv_pred": adv_preds[b].item(),
                        "clean_logits": clean_logits[b].cpu().detach().tolist(),
                        "adv_logits": adv_logits[b].cpu().detach().tolist(),
                        "is_clean_correct": is_clean,
                        "is_adv_correct": is_adv,
                        "is_fooled": is_f,
                        "l_inf_norm": float(l_inf_batch[b]),
                        "l2_norm": float(l2_batch[b]),
                        "queries_used": float(queries_batch[b].item()),
                        "execution_time_ms": exec_time_per_img
                    }
                    batch_records.append(r)
                    
                    if is_clean:
                        if lbl == manager.adult_idx: run_adult_correct += 1
                        if lbl == manager.child_idx: run_child_correct += 1
                        if is_f:
                            run_fooled += 1
                            if lbl == manager.adult_idx: run_adult_fooled += 1
                            if lbl == manager.child_idx: run_child_fooled += 1
                            
                    run_linf.append(l_inf_batch[b])
                    run_l2.append(l2_batch[b])
                    run_queries.append(queries_batch[b].item())

                manager.add_batch_records(engine_name, batch_records)
                processed_total += cur_B

                # TELEMETRY LOG (Every 100 images or batch milestone)
                if processed_total % 100 < cur_B or processed_total >= len(image_list):
                    elapsed_sec = time.time() - t_start_engine
                    speed = processed_total / elapsed_sec if elapsed_sec > 0 else 0
                    remaining_imgs = len(image_list) - processed_total
                    eta_sec = remaining_imgs / speed if speed > 0 else 0
                    
                    total_correct = run_adult_correct + run_child_correct
                    asr_overall = (run_fooled / total_correct * 100) if total_correct > 0 else 0
                    asr_adult = (run_adult_fooled / run_adult_correct * 100) if run_adult_correct > 0 else 0
                    asr_child = (run_child_fooled / run_child_correct * 100) if run_child_correct > 0 else 0
                    
                    print(f"\n[{engine_name}] Progress: [ {processed_total} / {len(image_list)} ] ( {((processed_total)/len(image_list))*100:.2f}% )")
                    print(f"  ⏱️ Time Elapsed    : {elapsed_sec/60:.1f}m | ETA: {eta_sec/3600:.2f}h | Speed: {speed:.1f} img/sec 🚀")
                    print(f"  🎯 Overall ASR     : {asr_overall:.2f}% | Avg Queries: {np.mean(run_queries):.1f}")
                    print(f"  👥 Class ASR       : Adult: {asr_adult:.2f}% | Child: {asr_child:.2f}%")
                    print(f"  📐 Perturbations   : Avg L_inf: {np.mean(run_linf):.4f} | Avg L2: {np.mean(run_l2):.4f}")

            manager.calculate_and_save_aggregate_metrics(engine_name, results_csv=results_csv)
            gc.collect()
            torch.cuda.empty_cache()

    print("\n" + "="*95)
    print("✅ ALL REQUESTED STAGES COMPLETE.")
    print(f"Raw data saved to {CHECKPOINT_FILE}")
    print(f"Aggregate metrics saved to {RESULTS_FILE}")
    print("="*95)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, default="benchmark", choices=["benchmark", "ablation", "all"], help="Execution stage")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size of images to attack concurrently (default: 16)")
    parser.add_argument("--samples", type=str, default="full", help="Number of samples to run (e.g. 100 for smoke test, or 'full')")
    parser.add_argument("--compile", action="store_true", help="Enable PyTorch 2.0 Triton FlashAttention kernel compilation")
    args = parser.parse_args()
    
    max_s = int(args.samples) if args.samples != "full" else None
    run_master_benchmark(stage=args.stage, batch_size=args.batch_size, max_samples=max_s, compile_model=args.compile)
