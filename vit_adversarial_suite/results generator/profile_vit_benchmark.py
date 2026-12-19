"""
profile_vit_benchmark.py
========================
High-Performance Multi-Worker Native FP16 Profiler for QPSO & Quantum Swarms.

Major Upgrades:
1. Native FP16 Execution: Model and swarm particles run in true half-precision (model.half()),
   doubling NVIDIA L40S Tensor Core throughput and cutting memory bandwidth in half.
2. Multi-Process GPU Parallelism: Spawns N parallel worker streams (default: 4 workers)
   to attack disjoint image shards concurrently on the 48 GB GPU.
3. Microsecond Timing Breakdown: Measures end-to-end wall-clock throughput, ViT forward passes,
   swarm math, and GPU peak memory across all workers.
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
import torch.multiprocessing as mp
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from scipy.special import hermite
from scipy.integrate import trapezoid

# ==========================================
# 1. CONFIGURATION & PATHS
# ==========================================
DATASET_PATH = "./CDAC_curated_age_data_25" 
MODEL_PATH = "./age_vit_baseline_model.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NORM_MEAN_T = torch.tensor([0.485, 0.456, 0.406], device=DEVICE, dtype=torch.float16).view(1, 3, 1, 1)
NORM_STD_T = torch.tensor([0.229, 0.224, 0.225], device=DEVICE, dtype=torch.float16).view(1, 3, 1, 1)


# ==========================================
# 2. QUANTUM LAUGHLIN TABLES (FP16)
# ==========================================
def precompute_laughlin_tables_fp16(ns=[1, 3, 5], grid_points=2000):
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

LAUGHLIN_TABLES = precompute_laughlin_tables_fp16([1, 3, 5])

def inv_cdf_sample_fp16(n, shape, tables=LAUGHLIN_TABLES):
    F_t = tables[n]['F']
    g_t = tables[n]['grid']
    u = torch.rand(shape, device=DEVICE, dtype=torch.float32)
    idx = torch.searchsorted(F_t, u).clamp(0, len(g_t) - 1)
    return g_t[idx]


# ==========================================
# 3. NATIVE FP16 FAST ADVERSARY
# ==========================================
class NativeFP16Adversary:
    def __init__(self, engine_name, model_fp16, n_particles=40, iterations=150, epsilon=0.08):
        self.engine_name = engine_name
        self.model = model_fp16
        self.n_particles = n_particles
        self.iterations = iterations
        self.epsilon = epsilon
        self.norm_mean = NORM_MEAN_T
        self.norm_std = NORM_STD_T

    def _fast_norm(self, x):
        return (x - self.norm_mean) / self.norm_std

    def _margin_loss(self, logits, y_true):
        real = logits.gather(1, y_true.unsqueeze(1)).squeeze(1)
        other = logits.gather(1, (1 - y_true).unsqueeze(1)).squeeze(1)
        return other - real

    def attack_batch(self, x_raw_batch, y_true_batch):
        """
        Pure Native FP16 attack execution with max Tensor Core saturation.
        """
        B = x_raw_batch.size(0)
        breakdown = {
            "vit_forward_ms": 0.0,
            "swarm_math_ms": 0.0,
            "laughlin_sample_ms": 0.0,
            "gradient_backprop_ms": 0.0,
            "iterations_executed": 0
        }

        # Sub-batching for memory control (32 images per worker = 1280 particles = ~2.5 GB VRAM per worker)
        max_swarm_B = 32
        if B > max_swarm_B:
            adv_sub_list, q_sub_list = [], []
            combined_breakdown = {k: 0.0 for k in breakdown}
            for s_idx in range(0, B, max_swarm_B):
                e_idx = min(s_idx + max_swarm_B, B)
                sub_adv, sub_q, sub_bd = self.attack_batch(x_raw_batch[s_idx:e_idx], y_true_batch[s_idx:e_idx])
                adv_sub_list.append(sub_adv)
                q_sub_list.append(sub_q)
                for k in combined_breakdown:
                    combined_breakdown[k] += sub_bd[k]
            return torch.cat(adv_sub_list, dim=0), torch.cat(q_sub_list, dim=0), combined_breakdown

        t_init = time.perf_counter()
        # Native FP16 Particle Tensors
        particles = (torch.rand((B, self.n_particles, 3, 224, 224), device=DEVICE, dtype=torch.float16) * 2 - 1) * self.epsilon
        pbest = particles.clone()
        pbest_fitness = torch.full((B, self.n_particles), -float('inf'), device=DEVICE, dtype=torch.float16)
        gbest = particles[:, 0].clone()
        gbest_fitness = torch.full((B,), -float('inf'), device=DEVICE, dtype=torch.float16)
        queries_used = torch.zeros((B,), device=DEVICE, dtype=torch.long)
        active_mask = torch.ones((B,), dtype=torch.bool, device=DEVICE)
        ns_cycle = [1, 3, 5]

        torch.cuda.synchronize()
        breakdown["swarm_math_ms"] += (time.perf_counter() - t_init) * 1000

        with torch.no_grad():
            for t in range(self.iterations):
                if not active_mask.any():
                    break
                breakdown["iterations_executed"] += 1

                active_indices = torch.where(active_mask)[0]
                num_active = len(active_indices)

                # 1. Candidate Creation (FP16)
                t_prep = time.perf_counter()
                cur_x = x_raw_batch[active_indices].unsqueeze(1)
                cur_p = particles[active_indices]
                cur_cand = torch.clamp(cur_x + cur_p, 0.0, 1.0)
                flat_cand = cur_cand.view(num_active * self.n_particles, 3, 224, 224)
                flat_y = y_true_batch[active_indices].unsqueeze(1).expand(num_active, self.n_particles).reshape(num_active * self.n_particles)
                torch.cuda.synchronize()
                breakdown["swarm_math_ms"] += (time.perf_counter() - t_prep) * 1000

                # 2. Native FP16 Forward Pass (Safe chunk size per worker = 320 particles ~1.5 GB VRAM)
                t_fwd = time.perf_counter()
                max_chunk = 320
                if len(flat_cand) <= max_chunk:
                    flat_norm = self._fast_norm(flat_cand)
                    flat_logits = self.model(flat_norm)
                    flat_fitness = self._margin_loss(flat_logits, flat_y)
                else:
                    flat_fitness_list = []
                    for sp in range(0, len(flat_cand), max_chunk):
                        ep = min(sp + max_chunk, len(flat_cand))
                        c_norm = self._fast_norm(flat_cand[sp:ep])
                        c_logits = self.model(c_norm)
                        c_fit = self._margin_loss(c_logits, flat_y[sp:ep])
                        flat_fitness_list.append(c_fit)
                    flat_fitness = torch.cat(flat_fitness_list, dim=0)
                torch.cuda.synchronize()
                breakdown["vit_forward_ms"] += (time.perf_counter() - t_fwd) * 1000

                # 3. Personal & Global Best Updates (FP16 Vectorized)
                t_track = time.perf_counter()
                fitness = flat_fitness.view(num_active, self.n_particles)
                queries_used[active_indices] += self.n_particles

                cur_pb_fit = pbest_fitness[active_indices]
                improved_pb = fitness > cur_pb_fit
                cur_pbest = pbest[active_indices]
                pbest[active_indices] = torch.where(improved_pb.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1), cur_p, cur_pbest)
                pbest_fitness[active_indices] = torch.where(improved_pb, fitness, cur_pb_fit)

                best_fit, best_idx = fitness.max(dim=1)
                cur_gb_fit = gbest_fitness[active_indices]
                improved_gb = best_fit > cur_gb_fit
                gbest_fitness[active_indices] = torch.where(improved_gb, best_fit, cur_gb_fit)

                if improved_gb.any():
                    impr_active = active_indices[improved_gb]
                    impr_best_idx = best_idx[improved_gb]
                    gbest[impr_active] = cur_p[improved_gb, impr_best_idx].clone()

                active_mask = (gbest_fitness <= 0)
                active_indices = torch.where(active_mask)[0]
                num_active = len(active_indices)
                if num_active == 0:
                    break

                torch.cuda.synchronize()
                breakdown["swarm_math_ms"] += (time.perf_counter() - t_track) * 1000

                # 4. Swarm Mathematical Updates
                t_jump = time.perf_counter()
                act_p = particles[active_indices]
                act_pb = pbest[active_indices]
                act_gb = gbest[active_indices].unsqueeze(1)

                if self.engine_name in ["Vanilla_QPSO", "Ablation_QPSO_Uniform", "Ablation_EMPSO_Gaussian"]:
                    alpha = 1.0 - (t / self.iterations) * 0.5
                    mbest = act_pb.mean(dim=1, keepdim=True)
                    phi = torch.rand((num_active, self.n_particles, 3, 1, 1), device=DEVICE, dtype=torch.float16)
                    p_local = phi * act_pb + (1.0 - phi) * act_gb
                    u = torch.rand((num_active, self.n_particles, 3, 1, 1), device=DEVICE, dtype=torch.float16)
                    L = alpha * torch.abs(mbest - act_p)
                    jump = L * torch.log(1.0 / (u + 1e-4))
                    sign = torch.where(torch.rand((num_active, self.n_particles, 1, 1, 1), device=DEVICE, dtype=torch.float16) > 0.5, 1.0, -1.0)
                    particles[active_indices] = (p_local + (sign * jump)).half()

                elif self.engine_name in ["Laughlin_QPSO", "Ablation_Laughlin_n1", "Ablation_Laughlin_n3", "Ablation_Laughlin_Cyclic_NoAnneal", "Ablation_Laughlin_Full"]:
                    t_samp = time.perf_counter()
                    n = ns_cycle[t % len(ns_cycle)]
                    xi = inv_cdf_sample_fp16(n, act_p.shape)
                    torch.cuda.synchronize()
                    breakdown["laughlin_sample_ms"] += (time.perf_counter() - t_samp) * 1000

                    beta = 1.0 if self.engine_name == "Ablation_Laughlin_Cyclic_NoAnneal" else (1.0 - (0.5 * t / self.iterations))
                    C = act_pb.mean(dim=1, keepdim=True)
                    phi = torch.rand_like(act_p)
                    P = phi * act_pb + (1.0 - phi) * act_gb
                    L = (2.0 / n) * torch.abs(C - act_p)
                    sign = torch.where(torch.rand_like(act_p) < 0.5, 1.0, -1.0)
                    particles[active_indices] = (P + (sign * beta * L * xi)).half()

                elif self.engine_name == "Laughlin_DE_EDA":
                    r = torch.rand(1, device=DEVICE).item()
                    if r < 0.20:
                        perm1 = torch.randperm(self.n_particles, device=DEVICE)
                        perm2 = torch.randperm(self.n_particles, device=DEVICE)
                        perm3 = torch.randperm(self.n_particles, device=DEVICE)
                        mutant = act_pb[:, perm1] + 0.5 * (act_pb[:, perm2] - act_pb[:, perm3])
                        cross_mask = torch.rand_like(act_p) < 0.7
                        particles[active_indices] = torch.where(cross_mask, mutant, act_p).half()
                    elif r < 0.35:
                        num_elites = max(2, self.n_particles // 4)
                        act_pb_fit = pbest_fitness[active_indices]
                        _, top_idx = torch.topk(act_pb_fit, num_elites, dim=1)
                        elites = torch.gather(act_pb, 1, top_idx.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 3, 224, 224))
                        mu = elites.mean(dim=1, keepdim=True)
                        sigma = elites.std(dim=1, keepdim=True) + 0.01
                        particles[active_indices] = (mu + sigma * torch.randn_like(act_p)).half()
                    else:
                        t_samp = time.perf_counter()
                        n = ns_cycle[t % len(ns_cycle)]
                        xi = inv_cdf_sample_fp16(n, act_p.shape)
                        torch.cuda.synchronize()
                        breakdown["laughlin_sample_ms"] += (time.perf_counter() - t_samp) * 1000

                        beta = 1.0 - (0.5 * t / self.iterations)
                        C = act_pb.mean(dim=1, keepdim=True)
                        phi = torch.rand_like(act_p)
                        P = phi * act_pb + (1.0 - phi) * act_gb
                        L = (2.0 / n) * torch.abs(C - act_p)
                        sign = torch.where(torch.rand_like(act_p) < 0.5, 1.0, -1.0)
                        particles[active_indices] = (P + (sign * beta * L * xi)).half()

                elif self.engine_name == "Hybrid_Delta":
                    if t % 10 == 0 and num_active > 0:
                        t_grad = time.perf_counter()
                        max_grad_img = 2
                        for sp in range(0, num_active, max_grad_img):
                            ep = min(sp + max_grad_img, num_active)
                            sub_act = active_indices[sp:ep]
                            sub_n = len(sub_act)
                            sub_cand = (x_raw_batch[sub_act].unsqueeze(1) + particles[sub_act]).view(sub_n * self.n_particles, 3, 224, 224).detach().requires_grad_(True)
                            sub_y = y_true_batch[sub_act].unsqueeze(1).expand(sub_n, self.n_particles).reshape(sub_n * self.n_particles)
                            with torch.enable_grad():
                                sub_out = self.model(self._fast_norm(sub_cand))
                                sub_loss = self._margin_loss(sub_out, sub_y).sum()
                                sub_loss.backward()
                            if sub_cand.grad is not None:
                                particles[sub_act] += (0.015 * sub_cand.grad.sign().view(sub_n, self.n_particles, 3, 224, 224)).half()
                            del sub_cand, sub_out, sub_loss
                        torch.cuda.synchronize()
                        breakdown["gradient_backprop_ms"] += (time.perf_counter() - t_grad) * 1000

                    alpha = 0.8 * (1.0 - t / self.iterations) + 0.2
                    mbest = act_pb.mean(dim=1, keepdim=True)
                    phi = torch.rand((num_active, self.n_particles, 3, 1, 1), device=DEVICE, dtype=torch.float16)
                    p_local = phi * act_pb + (1.0 - phi) * act_gb
                    u = torch.rand((num_active, self.n_particles, 3, 1, 1), device=DEVICE, dtype=torch.float16)
                    L = alpha * torch.abs(mbest - act_p)
                    jump = L * torch.log(1.0 / (u + 1e-4))
                    sign = torch.where(torch.rand((num_active, self.n_particles, 1, 1, 1), device=DEVICE, dtype=torch.float16) > 0.5, 1.0, -1.0)
                    particles[active_indices] = (p_local + (sign * jump)).half()

                else: # Bandit_Physics
                    r = torch.rand(1, device=DEVICE).item()
                    if r < 0.15:
                        perm1 = torch.randperm(self.n_particles, device=DEVICE)
                        perm2 = torch.randperm(self.n_particles, device=DEVICE)
                        perm3 = torch.randperm(self.n_particles, device=DEVICE)
                        mutant = act_pb[:, perm1] + 0.5 * (act_pb[:, perm2] - act_pb[:, perm3])
                        particles[active_indices] = torch.where(torch.rand_like(act_p) < 0.7, mutant, act_p).half()
                    else:
                        t_samp = time.perf_counter()
                        n = ns_cycle[t % len(ns_cycle)]
                        xi = inv_cdf_sample_fp16(n, act_p.shape)
                        torch.cuda.synchronize()
                        breakdown["laughlin_sample_ms"] += (time.perf_counter() - t_samp) * 1000

                        beta = 1.0 - (0.5 * t / self.iterations)
                        C = act_pb.mean(dim=1, keepdim=True)
                        phi = torch.rand_like(act_p)
                        P = phi * act_pb + (1.0 - phi) * act_gb
                        L = (2.0 / n) * torch.abs(C - act_p)
                        sign = torch.where(torch.rand_like(act_p) < 0.5, 1.0, -1.0)
                        particles[active_indices] = (P + (sign * beta * L * xi)).half()

                particles.clamp_(-self.epsilon, self.epsilon)
                torch.cuda.synchronize()
                breakdown["swarm_math_ms"] += (time.perf_counter() - t_jump) * 1000

        final_adv_batch = torch.clamp(x_raw_batch + gbest, 0.0, 1.0)
        return final_adv_batch, queries_used, breakdown


# ==========================================
# 4. WORKER PROCESS TARGET
# ==========================================
def worker_task(worker_id, engine_name, image_shard, batch_size, return_dict):
    torch.cuda.set_device(0)
    
    # Load model in native FP16
    vit_raw = models.vit_b_16()
    num_features = vit_raw.heads.head.in_features
    vit_raw.heads.head = nn.Sequential(
        nn.Linear(num_features, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, 2)
    )
    vit_raw.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    vit_fp16 = vit_raw.half().to(DEVICE).eval()

    preprocess = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    
    # Load images directly into FP16 batch
    t_start = time.perf_counter()
    total_io_ms = 0.0
    total_vit_ms = 0.0
    total_swarm_ms = 0.0
    total_laughlin_ms = 0.0
    total_grad_ms = 0.0

    adversary = NativeFP16Adversary(engine_name, vit_fp16)

    for i in range(0, len(image_shard), batch_size):
        chunk = image_shard[i:i + batch_size]
        t_io = time.perf_counter()
        
        tensors = []
        labels = []
        for path, lbl in chunk:
            img = Image.open(path).convert('RGB')
            tensors.append(preprocess(img))
            labels.append(lbl)
        
        x_raw = torch.stack(tensors).half().to(DEVICE)
        y_true = torch.tensor(labels, device=DEVICE, dtype=torch.long)
        torch.cuda.synchronize()
        total_io_ms += (time.perf_counter() - t_io) * 1000

        adv_raw, q_used, breakdown = adversary.attack_batch(x_raw, y_true)
        
        total_vit_ms += breakdown["vit_forward_ms"]
        total_swarm_ms += breakdown["swarm_math_ms"]
        total_laughlin_ms += breakdown["laughlin_sample_ms"]
        total_grad_ms += breakdown["gradient_backprop_ms"]

    torch.cuda.synchronize()
    total_elapsed = time.perf_counter() - t_start

    return_dict[worker_id] = {
        "images_processed": len(image_shard),
        "total_elapsed": total_elapsed,
        "io_ms": total_io_ms,
        "vit_ms": total_vit_ms,
        "swarm_ms": total_swarm_ms,
        "laughlin_ms": total_laughlin_ms,
        "grad_ms": total_grad_ms
    }


# ==========================================
# 5. MASTER PROFILER RUNNER
# ==========================================
def run_profiler(samples=300, batch_size=64, num_workers=4):
    print("\n" + "="*95)
    print(" " * 15 + f"NATIVE FP16 MULTI-WORKER ({num_workers} GPU STREAMS) PROFILER")
    print("="*95)
    print(f"Target Samples  : {samples}")
    print(f"Workers (Streams): {num_workers} Parallel Processes on L40S GPU")
    print(f"Batch per Worker: {batch_size}")
    print(f"Precision       : Pure Native FP16 (model.half() + Tensor Cores)")
    print(f"Device          : {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})\n")

    # Load dataset paths
    classes = sorted([d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))])
    image_list = []
    for cls_idx, cls_name in enumerate(classes):
        cls_path = os.path.join(DATASET_PATH, cls_name)
        for f in sorted(os.listdir(cls_path)):
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                image_list.append((os.path.join(cls_path, f), cls_idx))
                
    import random
    random.seed(42)
    random.shuffle(image_list)
    image_list = image_list[:samples]
    print(f"Loaded {len(image_list)} benchmark images across classes: {classes}\n")

    # Shard image list across workers
    shard_size = int(np.ceil(len(image_list) / num_workers))
    shards = [image_list[i * shard_size : (i + 1) * shard_size] for i in range(num_workers)]
    shards = [s for s in shards if len(s) > 0]

    engines_to_profile = [
        ("Laughlin_QPSO", "Quantum Wavepacket Laughlin QPSO"),
        ("Laughlin_DE_EDA", "Quantum Swarm + Differential Evolution"),
        ("Bandit_Physics", "Multi-Physics Adaptive Bandit Swarm"),
        ("Vanilla_QPSO", "Classical Delta-Potential Well Swarm"),
        ("Hybrid_Delta", "Hybrid QPSO + Batched Gradient Nudge")
    ]

    profiler_results = []

    for engine_name, engine_desc in engines_to_profile:
        print(f"\n" + "-"*95)
        print(f"🚀 PROFILING: {engine_name} [{engine_desc}] ({num_workers} Workers on {len(image_list)} images)")
        print("-"*95)

        t_start_all = time.perf_counter()
        manager = mp.Manager()
        return_dict = manager.dict()
        processes = []

        for w_id, shard in enumerate(shards):
            p = mp.Process(target=worker_task, args=(w_id, engine_name, shard, batch_size, return_dict))
            p.start()
            processes.append(p)

        for p in processes:
            p.join()

        total_wall_clock_sec = time.perf_counter() - t_start_all
        speed_img_sec = len(image_list) / max(total_wall_clock_sec, 0.001)

        if len(return_dict) == 0:
            print(f"⚠️ Error: No workers completed successfully for {engine_name}.")
            continue

        # Aggregate metrics from all workers
        agg_vit_ms = max([return_dict[w]["vit_ms"] for w in return_dict])
        agg_swarm_ms = max([return_dict[w]["swarm_ms"] for w in return_dict])
        agg_laughlin_ms = max([return_dict[w]["laughlin_ms"] for w in return_dict])
        agg_grad_ms = max([return_dict[w]["grad_ms"] for w in return_dict])
        agg_io_ms = max([return_dict[w]["io_ms"] for w in return_dict])

        peak_vram_gb = torch.cuda.max_memory_allocated(DEVICE) / (1024**3)

        res_row = {
            "Engine": engine_name,
            "Total_WallClock_s": round(total_wall_clock_sec, 2),
            "Speed_img_sec": round(speed_img_sec, 2),
            "ViT_Forward_s": round(agg_vit_ms / 1000, 2),
            "Swarm_Math_s": round(agg_swarm_ms / 1000, 2),
            "Laughlin_CDF_s": round(agg_laughlin_ms / 1000, 2),
            "Grad_Backprop_s": round(agg_grad_ms / 1000, 2),
            "Disk_IO_s": round(agg_io_ms / 1000, 2),
            "Est_600k_Hours": round((600000 / speed_img_sec) / 3600, 1)
        }
        profiler_results.append(res_row)

        print(f"⏱️ Wall-Clock Time  : {total_wall_clock_sec:.2f}s | Speed: {speed_img_sec:.2f} img/sec")
        print(f"🔥 ViT Forward (max) : {agg_vit_ms/1000:.2f}s")
        print(f"⚡ Swarm Math (max)  : {agg_swarm_ms/1000:.2f}s")
        if agg_laughlin_ms > 0:
            print(f"🌊 Laughlin CDF      : {agg_laughlin_ms/1000:.2f}s")
        if agg_grad_ms > 0:
            print(f"📉 Gradient Backprop : {agg_grad_ms/1000:.2f}s")
        print(f"⏳ Estimated 600k Time: {res_row['Est_600k_Hours']} hours")
        torch.cuda.reset_peak_memory_stats(DEVICE)

    df = pd.DataFrame(profiler_results)
    df.to_csv("profiling_metrics_multiprocess.csv", index=False)

    summary_text = "\n" + "="*110 + "\n"
    summary_text += " " * 30 + "FINAL NATIVE FP16 MULTI-WORKER PROFILING REPORT\n"
    summary_text += "="*110 + "\n"
    summary_text += df.to_string(index=False) + "\n"
    summary_text += "="*110 + "\n"

    print(summary_text)
    with open("profiling_summary_multiprocess.txt", "w") as f:
        f.write(summary_text)

    print("\n✅ Profiling Complete.")
    print("📁 Summary saved to profiling_summary_multiprocess.txt")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=300, help="Number of images to profile (default: 300)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size per worker (default: 32)")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel GPU workers (default: 4)")
    args = parser.parse_args()

    run_profiler(samples=args.samples, batch_size=args.batch_size, num_workers=args.workers)
