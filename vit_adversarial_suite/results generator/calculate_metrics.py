"""
calculate_metrics.py  —  Adversarial Benchmark
- After each engine: stats appended to CSV, VRAM fully freed, checkpoint saved
- On restart: completed engines skipped automatically
- On single-image OOM: that image skipped, run continues
"""

import os
import gc
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import stats
from torchvision import transforms

# ──────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────
DEVICE           = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH       = "./age_vit_baseline_model.pth"
CLEAN_DATA_DIR   = "./clean_balanced_dataset_3000"
REPORT_FILENAME  = "adversarial_benchmark_report_3000.csv"
CHECKPOINT_FILE  = "benchmark_checkpoint.json"

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD  = [0.229, 0.224, 0.225]


# ──────────────────────────────────────────────────────────────
# ViTAttacker — defined locally, no dangerous imports
# ──────────────────────────────────────────────────────────────
class ViTAttacker:
    def __init__(self, model, epsilon=0.03, alpha=0.01, iterations=20):
        self.model      = model
        self.epsilon    = epsilon
        self.alpha      = alpha
        self.iterations = iterations
        self._norm      = transforms.Normalize(NORM_MEAN, NORM_STD)

    def pgd(self, images_raw, labels):
        original  = images_raw.detach().clone()
        perturbed = images_raw.detach().clone()
        for _ in range(self.iterations):
            perturbed.requires_grad_(True)
            outputs = self.model(self._norm(perturbed))
            loss    = F.cross_entropy(outputs, labels)
            self.model.zero_grad()
            loss.backward()
            with torch.no_grad():
                adv       = perturbed + self.alpha * perturbed.grad.sign()
                eta       = torch.clamp(adv - original, -self.epsilon, self.epsilon)
                perturbed = torch.clamp(original + eta, 0.0, 1.0).detach()
        return perturbed


# ──────────────────────────────────────────────────────────────
# IMPORTS — only classes, no module-level side effects
# ──────────────────────────────────────────────────────────────
from create_hybrid_delta_potential_well_qpso_dataset import (
    load_trained_model,
    HybridQPSOAdversary,
)
from create_delta_potential_well_qpso_dataset  import VanillaQPSOAdversary
from create_laughlin_qpso_dataset              import LaughlinQPSOAdversary
from create_laughlin_de_eda_qpso_dataset       import HybridLaughlinAdversary
from create_bandit_multi_physics_laughlin_delta_potential_dataset import (
    BanditMultiPhysicsAdversary,
)
from create_susy_adversarial_attack import SUSYAdversary
from create_exceptional_polynomialGameTheory import GameTheoryExceptionalAdversary


# ──────────────────────────────────────────────────────────────
# TRANSFORMS
# ──────────────────────────────────────────────────────────────
raw_transform  = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])
norm_only      = transforms.Normalize(NORM_MEAN, NORM_STD)
full_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])


# ──────────────────────────────────────────────────────────────
# DATASET HELPER
# ──────────────────────────────────────────────────────────────
def get_sorted_clean_list(root_dir):
    classes = sorted([
        d for d in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, d))
    ])
    image_list = []
    for cls_name in classes:
        cls_path = os.path.join(root_dir, cls_name)
        for f in sorted(os.listdir(cls_path)):
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_list.append((os.path.join(cls_path, f), cls_name))
    return image_list, classes


# ──────────────────────────────────────────────────────────────
# VRAM CLEANUP HELPER
# ──────────────────────────────────────────────────────────────
def free_vram(engine):
    """
    Completely free all GPU memory held by an engine after it finishes.
    Steps:
      1. Delete the engine object (releases particle tensors, tables, bandit state)
      2. Call empty_cache() to return CUDA memory blocks to the OS allocator
      3. gc.collect() to catch any remaining Python-level references
    The model itself is kept alive — it is shared across all engines.
    """
    del engine
    gc.collect()
    torch.cuda.empty_cache()
    gc.collect()  # second pass catches anything freed by the first


# ──────────────────────────────────────────────────────────────
# CHECKPOINT HELPERS
# ──────────────────────────────────────────────────────────────
def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, 'r') as f:
            data = json.load(f)
        print(f"📂 Checkpoint found — already completed: {list(data.keys())}")
        return data
    return {}


def append_checkpoint(checkpoint, engine_name, clean_flags, adv_flags, stats_row):
    """
    Append this engine's results to the checkpoint file.
    Raw flags are stored so you can recompute stats later if needed.
    """
    checkpoint[engine_name] = {
        "clean_flags": clean_flags,
        "adv_flags":   adv_flags,
        "stats":       stats_row,
    }
    with open(CHECKPOINT_FILE, 'w') as f:
        json.dump(checkpoint, f, indent=2)
    print(f"  💾 Appended to checkpoint → {CHECKPOINT_FILE}")


def append_csv_row(stats_row):
    """
    Append one engine's stats row to the CSV immediately.
    Creates the file with header if it doesn't exist yet,
    otherwise appends without rewriting the header.
    """
    df_row = pd.DataFrame([stats_row])
    write_header = not os.path.exists(REPORT_FILENAME)
    df_row.to_csv(REPORT_FILENAME, mode='a', header=write_header, index=False)
    print(f"  📊 Appended to CSV → {REPORT_FILENAME}")


# ──────────────────────────────────────────────────────────────
# STATISTICS HELPER
# ──────────────────────────────────────────────────────────────
def compute_stats(engine_name, clean_flags, adv_flags):
    clean_arr = np.array(clean_flags, dtype=np.float64)
    adv_arr   = np.array(adv_flags,   dtype=np.float64)

    clean_acc = clean_arr.mean() * 100
    cls_error = (1 - adv_arr.mean()) * 100
    asr       = np.mean((clean_arr == 1) & (adv_arr == 0)) * 100
    t_stat, p_val = stats.ttest_rel(clean_arr, adv_arr)

    return {
        "Engine":                 engine_name,
        "Clean_Accuracy_%":       f"{clean_acc:.2f}%",
        "Classification_Error_%": f"{cls_error:.2f}%",
        "ASR_%":                  f"{asr:.2f}%",
        "t_statistic":            f"{t_stat:.4f}",
        "p_value":                f"{p_val:.4e}",
    }


# ──────────────────────────────────────────────────────────────
# SINGLE ENGINE RUNNER
# ──────────────────────────────────────────────────────────────
def run_engine(name, engine, model, image_paths, classes):
    """
    Run one engine over all images.
    Returns (clean_flags, adv_flags, l_inf_list, l2_list).
    """
    clean_flags = []
    adv_flags   = []
    l_inf_list  = []  # NEW: Tracks max pixel change
    l2_list     = []  # NEW: Tracks total noise energy

    for i, (path, cls_name) in enumerate(image_paths):
        target_label = classes.index(cls_name)

        # ── A. Clean prediction ──────────────────────────────
        img_norm = full_transform(Image.open(path).convert('RGB')).unsqueeze(0).to(DEVICE)
        img_raw = raw_transform(Image.open(path).convert('RGB')).unsqueeze(0).to(DEVICE) # Needed for metrics

        with torch.no_grad():
            clean_pred = model(img_norm).argmax(dim=1).item()

        del img_norm
        clean_flags.append(int(clean_pred == target_label))

        # Initialize metrics to 0 in case the attack fails or OOMs
        l_inf, l2 = 0.0, 0.0

        # ── B. Adversarial prediction ────────────────────────
        try:
            if name == "FGSM_PGD":
                adv_raw  = engine.pgd(img_raw, torch.tensor([target_label], device=DEVICE))
                
                # --- METRICS CALCULATION ---
                delta = adv_raw - img_raw
                l_inf = torch.max(torch.abs(delta)).item()
                l2 = torch.norm(delta.view(delta.size(0), -1), p=2, dim=1).mean().item()

                with torch.no_grad():
                    adv_pred = model(norm_only(adv_raw.squeeze(0)).unsqueeze(0)).argmax(dim=1).item()
                del adv_raw

            # --- NEW: ROUTE FOR YOUR SOTA ATTACKERS ---
            elif name in ["SUSY", "Exceptional_Poly_Game"]:
                target_tensor = torch.tensor([target_label], device=DEVICE)
                # Pass a "batch of 1" to your new attackers
                adv_raw, _ = engine.attack_batch(img_raw, target_tensor)
                
                # --- METRICS CALCULATION ---
                delta = adv_raw - img_raw
                l_inf = torch.max(torch.abs(delta)).item()
                l2 = torch.norm(delta.view(delta.size(0), -1), p=2, dim=1).mean().item()

                with torch.no_grad():
                    adv_pred = model(norm_only(adv_raw.squeeze(0)).unsqueeze(0)).argmax(dim=1).item()
                del adv_raw

            elif name == "Hybrid_Delta":
                adv_tensor, _, _, _ = engine.attack(path)
                
                # --- METRICS CALCULATION ---
                delta = adv_tensor.to(DEVICE) - img_raw
                l_inf = torch.max(torch.abs(delta)).item()
                l2 = torch.norm(delta.view(delta.size(0), -1), p=2, dim=1).mean().item()

                adv_norm = norm_only(adv_tensor.squeeze(0)).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    adv_pred = model(adv_norm).argmax(dim=1).item()
                del adv_tensor, adv_norm

            else:
                # VanillaQPSO / LaughlinQPSO / etc.
                adv_tensor, _, _ = engine.attack(path)
                
                # --- METRICS CALCULATION ---
                delta = adv_tensor.to(DEVICE) - img_raw
                l_inf = torch.max(torch.abs(delta)).item()
                l2 = torch.norm(delta.view(delta.size(0), -1), p=2, dim=1).mean().item()

                adv_norm = norm_only(adv_tensor.squeeze(0)).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    adv_pred = model(adv_norm).argmax(dim=1).item()
                del adv_tensor, adv_norm

        except RuntimeError as e:
            # Single-image OOM — skip gracefully
            print(f"\n  ⚠️  OOM on image {i} ({os.path.basename(path)}): {e}")
            torch.cuda.empty_cache()
            gc.collect()
            adv_pred = clean_pred # Fails the attack

        del img_raw # Clean up
        
        # Save results for this image
        adv_flags.append(int(adv_pred == target_label))
        l_inf_list.append(l_inf)
        l2_list.append(l2)

        if (i + 1) % 100 == 0:
            running_err = (1 - np.mean(adv_flags)) * 100
            print(f"  [{i+1:4d}/{len(image_paths)}]  "
                  f"running cls-error : {running_err:.2f}% | Avg L2: {np.mean(l2_list):.4f}")

    # Notice we now return 4 things!
    return clean_flags, adv_flags, l_inf_list, l2_list


# ──────────────────────────────────────────────────────────────
# MAIN BENCHMARK
# ──────────────────────────────────────────────────────────────
def run_master_benchmark():
    model = load_trained_model(MODEL_PATH).to(DEVICE)
    model.eval()

    image_paths, classes = get_sorted_clean_list(CLEAN_DATA_DIR)
    print(f"Dataset : {len(image_paths)} images  |  Classes : {classes}\n")

    # Engine factory — creates one engine at a time (not all at once)
    # so only one engine's tensors are in VRAM at any moment
    engine_factories = {
        "FGSM_PGD":        lambda: ViTAttacker(model, epsilon=0.08, alpha=0.002, iterations=100),
        "Vanilla_QPSO":    lambda: VanillaQPSOAdversary(model),
        "Laughlin_QPSO":   lambda: LaughlinQPSOAdversary(model),
        "Laughlin_DE_EDA": lambda: HybridLaughlinAdversary(model),
        "Hybrid_Delta":    lambda: HybridQPSOAdversary(model),
        "Bandit_Physics":  lambda: BanditMultiPhysicsAdversary(model),
        # Add to your engine list/dictionary:
        "SUSY": lambda: SUSYAdversary(
                                        model, iterations=100, alpha=0.002, epsilon=0.08, superpotential='morse', beta=5.0
                                    ),
        "Exceptional_Poly_Game": lambda: GameTheoryExceptionalAdversary(
                                                                        model, iterations=100, alpha=0.002, epsilon=0.08, game_type='Nash'
                                                                        ),
    }

    checkpoint = load_checkpoint()

    for name, factory in engine_factories.items():
        
        # --- NEW SMART SKIP LOGIC ---
        if name in checkpoint:
            # Check if the dictionary for this engine has the new metrics
            if 'Avg_L2' in checkpoint[name]:
                print(f"⏭️  Skipping {name} (already has L2 metrics)")
                continue
            else:
                print(f"🔄  Re-running {name} (Missing L2 metrics for NeurIPS report)...")
        elif "done" in checkpoint and name in checkpoint["done"]:
            # Fallback for older checkpoint formats
            print(f"🔄  Re-running {name} (Found in 'done' list but missing metric data)...")
        # ----------------------------

        print(f"{'='*60}\n🚀  Engine : {name}\n{'='*60}")

        # ── Create engine — only ONE lives in VRAM at a time ─
        engine = factory()

       # ── Run all 3000 images ──────────────────────────────
        clean_flags, adv_flags, l_inf_list, l2_list = run_engine(name, engine, model, image_paths, classes)

        # ── Compute stats ────────────────────────────────────
        stats_row = compute_stats(name, clean_flags, adv_flags)
        
        # Add the averages for your NeurIPS report
        stats_row['Avg_L_inf'] = round(np.mean(l_inf_list), 4)
        stats_row['Avg_L2']    = round(np.mean(l2_list), 4)

        print(f"\n  ✅  {name}")
        print(f"      Clean Acc  : {stats_row['Clean_Accuracy_%']}")
        print(f"      Cls Error  : {stats_row['Classification_Error_%']}")
        print(f"      ASR        : {stats_row['ASR_%']}")
        print(f"      Avg L_inf  : {stats_row['Avg_L_inf']}")
        print(f"      Avg L2     : {stats_row['Avg_L2']}")
        print(f"      t-statistic: {stats_row['t_statistic']}   "
              f"p-value: {stats_row['p_value']}")
        # ── Save results immediately ─────────────────────────
        append_csv_row(stats_row)                                     # → CSV
        append_checkpoint(checkpoint, name, clean_flags, adv_flags,  # → JSON
                          stats_row)

        # ── FREE ALL VRAM before next engine ─────────────────
        free_vram(engine)
        print(f"  🧹 VRAM freed after {name}\n")

    # ── Final summary ────────────────────────────────────────
    print("\n" + "=" * 60)
    print("ADVERSARIAL BENCHMARK COMPLETE")
    print(f"CSV    → {REPORT_FILENAME}")
    print(f"JSON   → {CHECKPOINT_FILE}")
    print("=" * 60)
    df = pd.read_csv(REPORT_FILENAME)
    print(df.to_string(index=False))


if __name__ == "__main__":
    run_master_benchmark()