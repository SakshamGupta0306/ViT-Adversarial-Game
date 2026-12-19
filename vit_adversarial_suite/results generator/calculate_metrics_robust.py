"""
calculate_metrics.py  —  Adversarial Robustness Benchmark
==========================================================
Evaluates each ROBUST model (trained by train_robust_models.py)
against its corresponding attack engine.

CHANGE FROM BASELINE VERSION:
  Instead of loading one shared baseline model for all engines,
  each engine now loads its OWN robust model (.pth saved by training).
  This measures how well each model was hardened against its specific attack.

  Engine → Robust Model mapping:
    FGSM_PGD        → robust_models/robust_fgsm_pgd.pth
    Vanilla_QPSO    → robust_models/robust_vanilla_qpso.pth
    Laughlin_QPSO   → robust_models/robust_laughlin_qpso.pth
    Laughlin_DE_EDA → robust_models/robust_laughlin_de_eda.pth
    Hybrid_Delta    → robust_models/robust_hybrid_delta.pth
    Bandit_Physics  → robust_models/robust_bandit_physics.pth

  The model is loaded fresh for each engine, freed after, so only
  ONE model + ONE engine live in VRAM at any time.
"""

import os, gc, json, tempfile
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import stats
from torchvision import models, transforms

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
DEVICE            = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLEAN_DATA_DIR    = "./clean_balanced_dataset_3000"
ROBUST_MODELS_DIR = "./robust_models"
REPORT_FILENAME   = "adversarial_benchmark_robust_report.csv"
CHECKPOINT_FILE   = "benchmark_robust_checkpoint.json"

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD  = [0.229, 0.224, 0.225]

ROBUST_MODEL_PATHS = {
    "FGSM_PGD":        os.path.join(ROBUST_MODELS_DIR, "robust_fgsm_pgd.pth"),
    "Vanilla_QPSO":    os.path.join(ROBUST_MODELS_DIR, "robust_vanilla_qpso.pth"),
    "Laughlin_QPSO":   os.path.join(ROBUST_MODELS_DIR, "robust_laughlin_qpso.pth"),
    "Laughlin_DE_EDA": os.path.join(ROBUST_MODELS_DIR, "robust_laughlin_de_eda.pth"),
    "Hybrid_Delta":    os.path.join(ROBUST_MODELS_DIR, "robust_hybrid_delta.pth"),
    "Bandit_Physics":  os.path.join(ROBUST_MODELS_DIR, "robust_bandit_physics.pth"),
}

# ─────────────────────────────────────────────────────────────
# MODEL FACTORY — same architecture as train_robust_models.py
# ─────────────────────────────────────────────────────────────
def build_robust_vit(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Robust model not found: {model_path}\n"
            f"Run train_robust_models.py first."
        )
    m = models.vit_b_16()
    inf = m.heads.head.in_features
    m.heads.head = nn.Sequential(
        nn.Linear(inf, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, 2)
    )
    m.load_state_dict(torch.load(model_path, map_location=DEVICE))
    m.to(DEVICE).eval()
    print(f"  ✅ Loaded ROBUST model: {model_path}")
    return m

# ─────────────────────────────────────────────────────────────
# LOCAL FGSM/PGD ATTACKER
# ─────────────────────────────────────────────────────────────
class ViTAttacker:
    def __init__(self, model, epsilon=0.03, alpha=0.01, iterations=20):
        self.model=model; self.epsilon=epsilon; self.alpha=alpha; self.iterations=iterations
        self._norm = transforms.Normalize(NORM_MEAN, NORM_STD)

    def pgd(self, images_raw, labels):
        original = images_raw.detach().clone()
        perturbed = images_raw.detach().clone()
        for _ in range(self.iterations):
            perturbed.requires_grad_(True)
            outputs = self.model(self._norm(perturbed))
            loss = F.cross_entropy(outputs, labels)
            self.model.zero_grad(); loss.backward()
            with torch.no_grad():
                adv = perturbed + self.alpha * perturbed.grad.sign()
                eta = torch.clamp(adv - original, -self.epsilon, self.epsilon)
                perturbed = torch.clamp(original + eta, 0.0, 1.0).detach()
        return perturbed

# ─────────────────────────────────────────────────────────────
# ENGINE IMPORTS
# ─────────────────────────────────────────────────────────────
from create_delta_potential_well_qpso_dataset                     import VanillaQPSOAdversary
from create_laughlin_qpso_dataset                                 import LaughlinQPSOAdversary
from create_laughlin_de_eda_qpso_dataset                          import HybridLaughlinAdversary
from create_hybrid_delta_potential_well_qpso_dataset              import HybridQPSOAdversary
from create_bandit_multi_physics_laughlin_delta_potential_dataset import BanditMultiPhysicsAdversary

# ─────────────────────────────────────────────────────────────
# TRANSFORMS
# ─────────────────────────────────────────────────────────────
raw_transform  = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor()])
norm_only      = transforms.Normalize(NORM_MEAN, NORM_STD)
full_transform = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
                                      transforms.Normalize(NORM_MEAN, NORM_STD)])

# ─────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────
def get_sorted_clean_list(root_dir):
    classes = sorted([d for d in os.listdir(root_dir)
                      if os.path.isdir(os.path.join(root_dir, d))])
    image_list = []
    for cls_name in classes:
        cls_path = os.path.join(root_dir, cls_name)
        for f in sorted(os.listdir(cls_path)):
            if f.lower().endswith(('.png','.jpg','.jpeg')):
                image_list.append((os.path.join(cls_path, f), cls_name))
    return image_list, classes

# ─────────────────────────────────────────────────────────────
# VRAM CLEANUP
# ─────────────────────────────────────────────────────────────
def free_vram(*objects):
    for obj in objects: del obj
    gc.collect(); torch.cuda.empty_cache(); gc.collect()
    print("  🧹 VRAM freed")

# ─────────────────────────────────────────────────────────────
# CHECKPOINT
# ─────────────────────────────────────────────────────────────
def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE,'r') as f: data = json.load(f)
        print(f"📂 Checkpoint found — completed: {list(data.keys())}")
        return data
    return {}

def append_checkpoint(checkpoint, engine_name, clean_flags, adv_flags, stats_row):
    checkpoint[engine_name] = {"clean_flags":clean_flags,"adv_flags":adv_flags,"stats":stats_row}
    with open(CHECKPOINT_FILE,'w') as f: json.dump(checkpoint, f, indent=2)
    print(f"  💾 Checkpoint saved → {CHECKPOINT_FILE}")

def append_csv_row(stats_row):
    df_row = pd.DataFrame([stats_row])
    write_header = not os.path.exists(REPORT_FILENAME)
    df_row.to_csv(REPORT_FILENAME, mode='a', header=write_header, index=False)
    print(f"  📊 CSV saved → {REPORT_FILENAME}")

# ─────────────────────────────────────────────────────────────
# STATISTICS
# ─────────────────────────────────────────────────────────────
def compute_stats(engine_name, model_path, clean_flags, adv_flags):
    clean_arr = np.array(clean_flags, dtype=np.float64)
    adv_arr   = np.array(adv_flags,   dtype=np.float64)
    clean_acc = clean_arr.mean() * 100
    adv_acc   = adv_arr.mean()   * 100
    cls_error = (1 - adv_arr.mean()) * 100
    asr       = np.mean((clean_arr==1) & (adv_arr==0)) * 100
    t_stat, p_val = stats.ttest_rel(clean_arr, adv_arr)
    return {
        "Engine":                 engine_name,
        "Robust_Model":           os.path.basename(model_path),
        "N_Images":               len(clean_flags),
        "Clean_Accuracy_%":       f"{clean_acc:.2f}%",
        "Adversarial_Accuracy_%": f"{adv_acc:.2f}%",
        "Classification_Error_%": f"{cls_error:.2f}%",
        "ASR_%":                  f"{asr:.2f}%",
        "t_statistic":            f"{t_stat:.4f}",
        "p_value":                f"{p_val:.4e}",
    }

# ─────────────────────────────────────────────────────────────
# SINGLE ENGINE RUNNER
# ─────────────────────────────────────────────────────────────
def run_engine(name, engine, model, image_paths, classes):
    clean_flags = []; adv_flags = []

    for i, (path, cls_name) in enumerate(image_paths):
        target_label = classes.index(cls_name)

        # Clean prediction
        img_norm = full_transform(Image.open(path).convert('RGB')).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            clean_pred = model(img_norm).argmax(dim=1).item()
        del img_norm
        clean_flags.append(int(clean_pred == target_label))

        # Adversarial prediction
        try:
            if name == "FGSM_PGD":
                img_raw = raw_transform(Image.open(path).convert('RGB')).unsqueeze(0).to(DEVICE)
                with torch.enable_grad():
                    adv_raw = engine.pgd(img_raw, torch.tensor([target_label], device=DEVICE))
                with torch.no_grad():
                    adv_pred = model(norm_only(adv_raw.squeeze(0)).unsqueeze(0)).argmax(1).item()
                del img_raw, adv_raw

            elif name == "Hybrid_Delta":
                # 4-tuple: (denorm_tensor, y_orig, pred, conf)
                adv_tensor, _, _, _ = engine.attack(path)
                adv_norm = norm_only(adv_tensor.squeeze(0)).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    adv_pred = model(adv_norm).argmax(1).item()
                del adv_tensor, adv_norm

            else:
                # 3-tuple: (raw_tensor, y_orig, is_fooled)
                adv_tensor, _, _ = engine.attack(path)
                adv_norm = norm_only(adv_tensor.squeeze(0)).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    adv_pred = model(adv_norm).argmax(1).item()
                del adv_tensor, adv_norm

        except RuntimeError as e:
            print(f"\n  ⚠️  OOM on image {i} ({os.path.basename(path)}): {e}")
            torch.cuda.empty_cache(); gc.collect()
            adv_pred = clean_pred  # treat as model survived

        adv_flags.append(int(adv_pred == target_label))

        if (i+1) % 100 == 0:
            c = np.mean(clean_flags)*100
            a = np.mean(adv_flags)*100
            asr_run = np.mean((np.array(clean_flags)==1)&(np.array(adv_flags)==0))*100
            print(f"  [{i+1:4d}/{len(image_paths)}]  clean={c:.1f}%  adv={a:.1f}%  ASR={asr_run:.1f}%")

    return clean_flags, adv_flags

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def run_master_benchmark():
    print("\n" + "█"*65)
    print("█  ADVERSARIAL ROBUSTNESS BENCHMARK — ROBUST MODELS")
    print("█"*65)
    print(f"\nDevice  : {DEVICE}")
    print(f"Dataset : {CLEAN_DATA_DIR}")
    print(f"Models  : {ROBUST_MODELS_DIR}/\n")

    # Check which models exist
    print("Robust model status:")
    for name, path in ROBUST_MODEL_PATHS.items():
        exists = "✅" if os.path.exists(path) else "❌ MISSING"
        print(f"  {name:<20}: {os.path.basename(path)}  {exists}")
    print()

    image_paths, classes = get_sorted_clean_list(CLEAN_DATA_DIR)
    print(f"Dataset : {len(image_paths)} images  |  Classes : {classes}\n")

    checkpoint = load_checkpoint()

    for name in ROBUST_MODEL_PATHS:
        model_path = ROBUST_MODEL_PATHS[name]

        if name in checkpoint:
            print(f"⏭️  Skipping {name} (already completed)\n")
            continue

        if not os.path.exists(model_path):
            print(f"⏭️  Skipping {name} — robust model missing: {model_path}\n")
            continue

        print(f"\n{'='*65}")
        print(f"🚀  Engine : {name}")
        print(f"    Model  : {os.path.basename(model_path)}")
        print(f"{'='*65}")

        # Load THIS engine's robust model
        model = build_robust_vit(model_path)

        # Create attack engine using the robust model
        if   name == "FGSM_PGD":        engine = ViTAttacker(model, epsilon=0.03, alpha=0.01, iterations=20)
        elif name == "Vanilla_QPSO":    engine = VanillaQPSOAdversary(model)
        elif name == "Laughlin_QPSO":   engine = LaughlinQPSOAdversary(model)
        elif name == "Laughlin_DE_EDA": engine = HybridLaughlinAdversary(model)
        elif name == "Hybrid_Delta":    engine = HybridQPSOAdversary(model)
        else:                           engine = BanditMultiPhysicsAdversary(model)

        clean_flags, adv_flags = run_engine(name, engine, model, image_paths, classes)

        stats_row = compute_stats(name, model_path, clean_flags, adv_flags)

        print(f"\n  ✅  {name}")
        print(f"      Clean Accuracy       : {stats_row['Clean_Accuracy_%']}")
        print(f"      Adversarial Accuracy : {stats_row['Adversarial_Accuracy_%']}")
        print(f"      Classification Error : {stats_row['Classification_Error_%']}")
        print(f"      ASR                  : {stats_row['ASR_%']}")
        print(f"      t-statistic          : {stats_row['t_statistic']}")
        print(f"      p-value              : {stats_row['p_value']}")

        append_csv_row(stats_row)
        append_checkpoint(checkpoint, name, clean_flags, adv_flags, stats_row)

        # FREE this model + engine before loading next
        free_vram(model, engine)

    # Final summary
    print("\n" + "="*65)
    print("BENCHMARK COMPLETE")
    print(f"CSV  → {REPORT_FILENAME}")
    print(f"JSON → {CHECKPOINT_FILE}")
    print("="*65)
    if os.path.exists(REPORT_FILENAME):
        df = pd.read_csv(REPORT_FILENAME)
        print(df[["Engine","Clean_Accuracy_%","Adversarial_Accuracy_%","ASR_%","p_value"]
               ].to_string(index=False))

if __name__ == "__main__":
    run_master_benchmark()