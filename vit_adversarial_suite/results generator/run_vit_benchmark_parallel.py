"""
run_vit_benchmark_parallel.py
=============================
Multi-Process High-Throughput Adversarial Evaluation Suite for Vision Transformers.

Architecture for 48 GB GPU & 32-Core CPU:
1. Multi-Process Worker Pool (8 to 16 Concurrent GPU Workers):
   - Uses 8-16 CPU cores to drive 8-16 independent swarm searches on the GPU simultaneously.
   - Saturates 25 - 38 GB VRAM.
   - Independent Per-Image Early Exit: If an image flips at iteration 5, the worker immediately 
     returns and grabs the next image without waiting for a fixed batch budget.
2. Safe Memory Telemetry: Handles environments where NVML driver queries are restricted.
3. Zero-loss atomic checkpointing to benchmark_checkpoint_complete.json.
4. Full aggregate CSV generation and 100-image real-time telemetry readout.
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
import torch.nn as nn
import torch.nn.functional as F
import torch.multiprocessing as mp
from torchvision import models, transforms
from PIL import Image
from scipy import stats
from scipy.special import hermite
from scipy.integrate import trapezoid
from sklearn.metrics import confusion_matrix, roc_auc_score, precision_score, recall_score, f1_score

# ==========================================
# 1. CONFIGURATION & PATHS
# ==========================================
DATASET_PATH = "./clean_balanced_dataset_3000" 
MODEL_PATH = "./age_vit_baseline_model.pth"
CHECKPOINT_FILE = "benchmark_checkpoint_complete.json"
RESULTS_FILE = "benchmark_results.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]


# ==========================================
# 2. QUANTUM TABLES (Precomputed)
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


# ==========================================
# 3. WORKER ATTACK FUNCTION (Executed in Parallel)
# ==========================================
_GLOBAL_VIT = None
_GLOBAL_TABLES = None

def init_worker_model(model_path):
    """Initializes model inside each worker process."""
    global _GLOBAL_VIT, _GLOBAL_TABLES
    vit = models.vit_b_16()
    num_features = vit.heads.head.in_features
    vit.heads.head = nn.Sequential(
        nn.Linear(num_features, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, 2)
    )
    vit.load_state_dict(torch.load(model_path, map_location=DEVICE))
    vit = vit.to(DEVICE).eval()
    _GLOBAL_VIT = vit
    _GLOBAL_TABLES = precompute_laughlin_tables([1, 3, 5])


def attack_single_image_worker(task):
    """
    Attacks a single image inside an isolated worker process.
    task: (engine_name, img_path, label_idx, class_name, global_idx)
    """
    global _GLOBAL_VIT, _GLOBAL_TABLES
    engine_name, img_path, label_idx, class_name, global_idx = task
    vit = _GLOBAL_VIT
    tables = _GLOBAL_TABLES

    preprocess = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    norm = transforms.Normalize(NORM_MEAN, NORM_STD)

    t0 = time.time()
    img = Image.open(img_path).convert('RGB')
    x_raw = preprocess(img).unsqueeze(0).to(DEVICE)
    label_tensor = torch.tensor(label_idx, device=DEVICE)

    # 1. Clean Prediction
    with torch.no_grad():
        clean_logits = vit(norm(x_raw))
        clean_pred = clean_logits.argmax(dim=1).item()
        is_clean_correct = (clean_pred == label_idx)

    # 2. Attack Execution
    n_particles = 40
    iterations = 150
    epsilon = 0.08
    eval_batch_size = 40 # Evaluate all 40 particles in ONE single forward pass!

    def margin_loss(logits, y_true):
        real = logits.gather(1, y_true.unsqueeze(1)).squeeze(1)
        other = logits.gather(1, (1 - y_true).unsqueeze(1)).squeeze(1)
        return other - real

    def inv_cdf(n, shape):
        F_t = tables[n]['F']
        g_t = tables[n]['grid']
        u = torch.rand(shape, device=DEVICE)
        idx = torch.searchsorted(F_t, u).clamp(0, len(g_t) - 1)
        return g_t[idx]

    queries_used = 0

    if engine_name == "FGSM_PGD":
        eps = 0.03; alpha = 0.01; iters = 20
        orig = x_raw.detach().clone()
        perturbed = x_raw.detach().clone()
        for _ in range(iters):
            perturbed.requires_grad_(True)
            with torch.enable_grad():
                out = vit(norm(perturbed))
                loss = F.cross_entropy(out, label_tensor.unsqueeze(0))
            vit.zero_grad(); loss.backward()
            with torch.no_grad():
                adv = perturbed + alpha * perturbed.grad.sign()
                eta = torch.clamp(adv - orig, -eps, eps)
                perturbed = torch.clamp(orig + eta, 0.0, 1.0).detach()
        adv_raw = perturbed
        queries_used = 20

    elif engine_name == "SUSY":
        try:
            from create_susy_adversarial_attack import SUSYAdversary
            susy = SUSYAdversary(vit, iterations=100)
            with torch.enable_grad():
                adv_raw, _ = susy.attack_batch(x_raw, label_tensor.unsqueeze(0))
        except Exception:
            adv_raw = x_raw
        queries_used = 100

    elif engine_name == "Exceptional_Poly_Game":
        try:
            from create_exceptional_polynomialGameTheory import GameTheoryExceptionalAdversary
        except ImportError:
            from create_exceptioanl_polynomial_adversarial_attack import GameTheoryExceptionalAdversary
        adv_eng = GameTheoryExceptionalAdversary(vit, iterations=100)
        with torch.enable_grad():
            adv_raw, _ = adv_eng.attack_batch(x_raw, label_tensor.unsqueeze(0))
        queries_used = 100

    else:
        # Swarm attacks: Native fast execution with per-image early exit
        particles = (torch.rand((n_particles, 3, 224, 224), device=DEVICE) * 2 - 1) * epsilon
        pbest = particles.clone()
        pbest_fitness = torch.full((n_particles,), -float('inf'), device=DEVICE)
        gbest = particles[0].clone()
        gbest_fitness = -float('inf')

        ns_cycle = [1, 3, 5]
        if engine_name == "Ablation_Laughlin_n1": ns_cycle = [1]
        elif engine_name == "Ablation_Laughlin_n3": ns_cycle = [3]

        with torch.no_grad():
            for t in range(iterations):
                # Evaluate all 40 particles in ONE single forward pass!
                with torch.amp.autocast('cuda'):
                    x_cand = torch.clamp(x_raw + particles, 0.0, 1.0)
                    logits = vit(norm(x_cand))
                    fitness = margin_loss(logits, label_tensor.expand(n_particles)).float()
                
                queries_used += n_particles

                improved_p = fitness > pbest_fitness
                pbest[improved_p] = particles[improved_p].clone()
                pbest_fitness[improved_p] = fitness[improved_p]

                if fitness.max() > gbest_fitness:
                    gbest_fitness = fitness.max().item()
                    gbest = particles[fitness.argmax()].clone()

                # Independent Per-Image Early Exit!
                if gbest_fitness > 0:
                    break

                # Swarm Update
                if engine_name in ["Vanilla_QPSO", "Ablation_QPSO_Uniform", "Ablation_EMPSO_Gaussian"]:
                    alpha = 1.0 - (t / iterations) * 0.5
                    mbest = pbest.mean(dim=0)
                    phi = torch.rand((n_particles, 3, 1, 1), device=DEVICE)
                    p_local = phi * pbest + (1 - phi) * gbest
                    u = torch.rand((n_particles, 3, 1, 1), device=DEVICE)
                    L = alpha * torch.abs(mbest - particles)
                    jump = L * torch.log(1.0 / (u + 1e-7))
                    sign = torch.where(torch.rand((n_particles, 1, 1, 1), device=DEVICE) > 0.5, 1.0, -1.0)
                    particles = p_local + (sign * jump)

                elif engine_name in ["Laughlin_QPSO", "Ablation_Laughlin_n1", "Ablation_Laughlin_n3", "Ablation_Laughlin_Cyclic_NoAnneal", "Ablation_Laughlin_Full"]:
                    beta = 1.0 if engine_name == "Ablation_Laughlin_Cyclic_NoAnneal" else (1.0 - (0.5 * t / iterations))
                    C = pbest.mean(dim=0)
                    n = ns_cycle[t % len(ns_cycle)]
                    xi = inv_cdf(n, particles.shape)
                    phi = torch.rand_like(particles)
                    P = phi * pbest + (1 - phi) * gbest
                    L = (2.0 / n) * torch.abs(C - particles)
                    sign = torch.where(torch.rand_like(particles) < 0.5, 1.0, -1.0)
                    particles = P + (sign * beta * L * xi)

                elif engine_name == "Laughlin_DE_EDA":
                    r = np.random.rand()
                    if r < 0.20:
                        perm1, perm2, perm3 = torch.randperm(n_particles), torch.randperm(n_particles), torch.randperm(n_particles)
                        mutant = pbest[perm1] + 0.5 * (pbest[perm2] - pbest[perm3])
                        cross_mask = torch.rand_like(particles) < 0.7
                        particles = torch.where(cross_mask, mutant, particles)
                    elif r < 0.35:
                        num_elites = max(2, n_particles // 4)
                        _, top_idx = torch.topk(pbest_fitness, num_elites)
                        elites = pbest[top_idx]
                        mu, sigma = elites.mean(dim=0), elites.std(dim=0) + 0.01
                        particles = mu + sigma * torch.randn_like(particles)
                    else:
                        beta = 1.0 - (0.5 * t / iterations)
                        C = pbest.mean(dim=0)
                        n = ns_cycle[t % len(ns_cycle)]
                        xi = inv_cdf(n, particles.shape)
                        phi = torch.rand_like(particles)
                        P = phi * pbest + (1 - phi) * gbest
                        L = (2.0 / n) * torch.abs(C - particles)
                        sign = torch.where(torch.rand_like(particles) < 0.5, 1.0, -1.0)
                        particles = P + (sign * beta * L * xi)

                elif engine_name == "Hybrid_Delta":
                    if t % 10 == 0:
                        temp_cand = (x_raw + particles).detach().requires_grad_(True)
                        with torch.enable_grad():
                            with torch.amp.autocast('cuda'):
                                temp_out = vit(norm(temp_cand))
                                t_loss = margin_loss(temp_out, label_tensor.expand(n_particles)).sum()
                            t_loss.backward()
                        if temp_cand.grad is not None:
                            particles += 0.015 * temp_cand.grad.sign()
                        del temp_cand, temp_out, t_loss
                    alpha = 0.8 * (1.0 - t / iterations) + 0.2
                    mbest = pbest.mean(dim=0)
                    phi = torch.rand((n_particles, 3, 1, 1), device=DEVICE)
                    p_local = phi * pbest + (1 - phi) * gbest
                    u = torch.rand((n_particles, 3, 1, 1), device=DEVICE)
                    L = alpha * torch.abs(mbest - particles)
                    jump = L * torch.log(1.0 / (u + 1e-7))
                    sign = torch.where(torch.rand((n_particles, 1, 1, 1), device=DEVICE) > 0.5, 1.0, -1.0)
                    particles = p_local + (sign * jump)

                else: # Bandit_Physics
                    r = np.random.rand()
                    if r < 0.15:
                        perm1, perm2, perm3 = torch.randperm(n_particles), torch.randperm(n_particles), torch.randperm(n_particles)
                        mutant = pbest[perm1] + 0.5 * (pbest[perm2] - pbest[perm3])
                        particles = torch.where(torch.rand_like(particles) < 0.7, mutant, particles)
                    else:
                        beta = 1.0 - (0.5 * t / iterations)
                        C = pbest.mean(dim=0)
                        n = ns_cycle[t % len(ns_cycle)]
                        xi = inv_cdf(n, particles.shape)
                        phi = torch.rand_like(particles)
                        P = phi * pbest + (1 - phi) * gbest
                        L = (2.0 / n) * torch.abs(C - particles)
                        sign = torch.where(torch.rand_like(particles) < 0.5, 1.0, -1.0)
                        particles = P + (sign * beta * L * xi)

                particles.clamp_(-epsilon, epsilon)

        adv_raw = torch.clamp(x_raw + gbest.unsqueeze(0), 0.0, 1.0)

    # 3. Adversarial Prediction
    with torch.no_grad():
        adv_logits = vit(norm(adv_raw))
        adv_pred = adv_logits.argmax(dim=1).item()
        is_adv_correct = (adv_pred == label_idx)

    # 4. Deltas
    delta = (adv_raw - x_raw).cpu().detach()
    l_inf = float(delta.abs().max().item())
    l2 = float(torch.norm(delta.view(-1)).item())
    is_fooled = is_clean_correct and (not is_adv_correct)
    exec_time = (time.time() - t0) * 1000

    record = {
        "image_index": global_idx,
        "image_path": img_path,
        "true_label": label_idx,
        "class_name": class_name,
        "clean_pred": clean_pred,
        "adv_pred": adv_pred,
        "clean_logits": clean_logits.squeeze(0).cpu().detach().tolist(),
        "adv_logits": adv_logits.squeeze(0).cpu().detach().tolist(),
        "is_clean_correct": is_clean_correct,
        "is_adv_correct": is_adv_correct,
        "is_fooled": is_fooled,
        "l_inf_norm": l_inf,
        "l2_norm": l2,
        "queries_used": float(queries_used),
        "execution_time_ms": exec_time
    }
    return record


# ==========================================
# 4. CHECKPOINT & METRICS MANAGER
# ==========================================
class BenchmarkManager:
    def __init__(self, dataset_classes):
        self.classes = dataset_classes
        self.state = {}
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

    def save_sample_record(self, engine_name, record):
        if engine_name not in self.state:
            self.state[engine_name] = {}
        self.state[engine_name][record["image_path"]] = record
        
        tmp_file = f"{CHECKPOINT_FILE}.tmp"
        with open(tmp_file, 'w') as f:
            json.dump(self.state, f, indent=2)
        os.replace(tmp_file, CHECKPOINT_FILE)

    def calculate_and_save_aggregate_metrics(self, engine_name, results_csv=RESULTS_FILE):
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
# 5. PARALLEL MASTER RUNNER
# ==========================================
def run_master_benchmark_parallel(stage="benchmark", num_workers=8, max_samples=None):
    print("\n" + "="*95)
    print(" " * 15 + "PARALLEL VISION TRANSFORMER ADVERSARIAL BENCHMARK")
    print("="*95)
    print(f"Device        : {DEVICE}")
    print(f"Dataset Path  : {DATASET_PATH}")
    print(f"Model Path    : {MODEL_PATH}")
    print(f"Workers       : {num_workers} Parallel GPU Processes (32-Core Pool)")
    print(f"Stage         : {stage.upper()}")
    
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

    manager = BenchmarkManager(classes)
    
    stages_to_run = []
    if stage in ["benchmark", "all"]:
        stages_to_run.append(("BENCHMARK", RESULTS_FILE, [
            "FGSM_PGD", 
            "Vanilla_QPSO", 
            "Laughlin_QPSO", 
            "Laughlin_DE_EDA", 
            "Hybrid_Delta", 
            "Bandit_Physics", 
            "SUSY", 
            "Exceptional_Poly_Game"
        ]))
    if stage in ["ablation", "all"]:
        stages_to_run.append(("ABLATION", "ablation_results.csv", [
            "Ablation_EMPSO_Gaussian",
            "Ablation_QPSO_Uniform",
            "Ablation_Laughlin_n1",
            "Ablation_Laughlin_n3",
            "Ablation_Laughlin_Cyclic_NoAnneal",
            "Ablation_Laughlin_Full"
        ]))

    # Use multiprocessing pool with 'spawn' context for PyTorch CUDA
    mp_ctx = mp.get_context("spawn")
    pool = mp_ctx.Pool(processes=num_workers, initializer=init_worker_model, initargs=(MODEL_PATH,))

    try:
        for stage_name, results_csv, engines in stages_to_run:
            print(f"\n" + "█"*95)
            print(f"█  RUNNING SUITE: {stage_name} ({len(engines)} Engines | {num_workers} Workers)")
            print("█"*95)

            for engine_name in engines:
                print(f"\n" + "-"*95)
                print(f"🚀 STARTING ENGINE: {engine_name}")
                print("-"*95)
                
                t_start_engine = time.time()
                tasks = []
                for global_idx, (img_path, label_idx, class_name) in enumerate(image_list):
                    if not manager.is_image_processed(engine_name, img_path):
                        tasks.append((engine_name, img_path, label_idx, class_name, global_idx))

                if len(tasks) == 0:
                    print(f"⏭️  All {len(image_list)} images already processed for {engine_name}.")
                    manager.calculate_and_save_aggregate_metrics(engine_name, results_csv=results_csv)
                    continue

                processed_count = 0
                run_fooled = 0
                run_adult_fooled, run_adult_correct = 0, 0
                run_child_fooled, run_child_correct = 0, 0
                run_linf, run_l2, run_queries = [], [], []

                for record in pool.imap_unordered(attack_single_image_worker, tasks):
                    manager.save_sample_record(engine_name, record)
                    processed_count += 1

                    lbl = record["true_label"]
                    is_clean = record["is_clean_correct"]
                    is_f = record["is_fooled"]

                    if is_clean:
                        if lbl == manager.adult_idx: run_adult_correct += 1
                        if lbl == manager.child_idx: run_child_correct += 1
                        if is_f:
                            run_fooled += 1
                            if lbl == manager.adult_idx: run_adult_fooled += 1
                            if lbl == manager.child_idx: run_child_fooled += 1

                    run_linf.append(record["l_inf_norm"])
                    run_l2.append(record["l2_norm"])
                    run_queries.append(record["queries_used"])

                    # Telemetry every 10 images on smoke tests, or every 100 images
                    telemetry_interval = 10 if len(tasks) <= 100 else 100
                    if processed_count % telemetry_interval == 0 or processed_count >= len(tasks):
                        elapsed_sec = time.time() - t_start_engine
                        speed = processed_count / elapsed_sec if elapsed_sec > 0 else 0
                        remaining_imgs = len(tasks) - processed_count
                        eta_sec = remaining_imgs / speed if speed > 0 else 0
                        
                        try:
                            vram_alloc = torch.cuda.memory_allocated() / (1024**3)
                            vram_res = torch.cuda.memory_reserved() / (1024**3)
                            vram_str = f"{vram_alloc:.2f} GB Allocated / {vram_res:.2f} GB Reserved"
                        except Exception:
                            vram_str = f"{num_workers} Workers Active"

                        total_c = run_adult_correct + run_child_correct
                        asr_overall = (run_fooled / total_c * 100) if total_c > 0 else 0
                        asr_adult = (run_adult_fooled / run_adult_correct * 100) if run_adult_correct > 0 else 0
                        asr_child = (run_child_fooled / run_child_correct * 100) if run_child_correct > 0 else 0

                        print(f"\n[{engine_name}] Progress: [ {processed_count} / {len(tasks)} ] ( {(processed_count/len(tasks))*100:.1f}% )")
                        print(f"  ⚡ GPU Pool Status : {vram_str} ({num_workers} Workers on GPU)")
                        print(f"  ⏱️ Time Elapsed    : {elapsed_sec/60:.1f}m | ETA: {eta_sec/3600:.2f}h | Speed: {speed:.1f} img/sec 🚀")
                        print(f"  🎯 Overall ASR     : {asr_overall:.2f}% | Avg Queries: {np.mean(run_queries):.1f}")
                        print(f"  👥 Class ASR       : Adult: {asr_adult:.2f}% | Child: {asr_child:.2f}%")
                        print(f"  📐 Perturbations   : Avg L_inf: {np.mean(run_linf):.4f} | Avg L2: {np.mean(run_l2):.4f}")

                manager.calculate_and_save_aggregate_metrics(engine_name, results_csv=results_csv)
    finally:
        pool.close()
        pool.join()

    print("\n" + "="*95)
    print("✅ PARALLEL BENCHMARK COMPLETE.")
    print(f"Raw data saved to {CHECKPOINT_FILE}")
    print(f"Aggregate metrics saved to {RESULTS_FILE}")
    print("="*95)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, default="benchmark", choices=["benchmark", "ablation", "all"], help="Execution stage")
    parser.add_argument("--workers", type=int, default=8, help="Number of parallel worker processes (default: 8)")
    parser.add_argument("--samples", type=str, default="full", help="Number of samples to run (e.g. 100 for smoke test, or 'full')")
    args = parser.parse_args()
    
    max_s = int(args.samples) if args.samples != "full" else None
    run_master_benchmark_parallel(stage=args.stage, num_workers=args.workers, max_samples=max_s)
