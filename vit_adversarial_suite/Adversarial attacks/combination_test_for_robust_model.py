"""
combination_test.py
===================
Grid-search over all (Hamiltonian × Game) combinations for each attack engine.

For each of the 6 engines, every combination of:
    Hamiltonians : TwoMode | BHM_MeanField | Entanglement   (3)
    Games        : Stackelberg | Lyapunov | Nash |
                   MultiAgent_Cooperative | ALS_QPSO | MultiAgent_Competitive (6)

gives 18 combinations per engine × 6 engines = 108 total mini-runs.

Each mini-run uses:
    • 50 images  (stratified: 25 Adult + 25 Child)
    • 3 training epochs
    • 4 eval metrics recorded per run

Outputs:
    ./combo_test_results/
        combo_results.json          ← raw scores for every combination
        summary_best_combos.csv     ← best combo per engine with scores
        plots/
            engine_FGSM_PGD_heatmap.png       ← 3×6 heatmap (Ham × Game)
            engine_Vanilla_QPSO_heatmap.png
            ... (one per engine)
            rank_bar_all_engines.png           ← grouped bar comparing all 108
            radar_best_combos.png              ← radar chart for top-6 winners
            lyapunov_convergence.png           ← V(t) curves for best combos
            ks_energy_breakdown.png            ← KS component bar chart

══════════════════════════════════════════════════════════════════════════════
WHAT EACH METRIC MEANS
══════════════════════════════════════════════════════════════════════════════
  adv_acc       : accuracy on adversarial examples AFTER training (higher=better)
  clean_acc     : accuracy on clean images after training (should stay high)
  loss_delta    : (loss_epoch1 - loss_epoch3) / loss_epoch1  (larger=faster convergence)
  lyapunov_rate : mean log-ratio of V(t) — negative means V is decreasing (stable)
  composite     : 0.4*adv_acc + 0.3*clean_acc + 0.2*loss_delta + 0.1*(-lyapunov_rate)

The COMPOSITE score is used to rank combinations and determine the winner.
"""

import os, gc, json, time, copy, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from torch.utils.data import DataLoader, Dataset, Subset
from PIL import Image
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_MODEL_PATH = "./age_vit_baseline_model.pth"
CLEAN_DATA_DIR  = "./clean_balanced_dataset_3000"
OUT_DIR         = "./combo_test_results"
PLOTS_DIR       = os.path.join(OUT_DIR, "plots")
RESULTS_JSON    = os.path.join(OUT_DIR, "combo_results.json")
SUMMARY_CSV     = os.path.join(OUT_DIR, "summary_best_combos.csv")

os.makedirs(PLOTS_DIR, exist_ok=True)

NORM_MEAN   = [0.485, 0.456, 0.406]
NORM_STD    = [0.229, 0.224, 0.225]
EPSILON     = 0.08
N_IMAGES    = 200      # images per mini-run (100 per class)
              # WHY 200: at N=50 accuracy std = ±6.5pp (too noisy to rank combos
              # reliably). At N=200 std = ±3.2pp — differences of ~3pp are
              # detectable, which is enough to distinguish real winners from noise
              # across 18 combos per engine. 200 also gives 25 batches/epoch at
              # MINI_BATCH=8, providing stable gradient estimates per epoch.
              # Total runtime: ~3.2h on RTX 3090 / ~2h on A100 (vs 0.8h at N=50).
MINI_EPOCHS = 7        # epochs per combination — increased from 5
              # WHY 7: the 5-epoch run showed adv_acc=0.500 for ALL combos.
              # ViT-B/16 needs ~7 epochs at LR=3e-5 to shift accuracy enough
              # that adv_acc becomes a real ranking signal (not just 50/50 noise).
              # loss_delta was reliable from epoch 1; adv_acc (0.4 composite weight)
              # only contributes true signal from epoch 6+. Adds ~40% time vs 5ep.
MINI_BATCH  = 8        # small batch for speed
LR_TEST     = 3e-5
MINI_ITER   = 15       # QPSO iterations (fast mode)
              # WHY 15 not 10: at 10 iters QPSO rarely converges on ViT.
              # 15 gives ~50% better adversarial quality without large time cost.
MINI_PART   = 12       # particles for test runs
              # WHY 12 not 8: 8 particles is too small for 224×224×3 space.
              # 12 fits in VRAM (4 per eval sub-batch × 3 sub-batches).

norm_only = transforms.Normalize(NORM_MEAN, NORM_STD)

ENGINES      = ['FGSM_PGD', 'Vanilla_QPSO', 'Laughlin_QPSO',
                'Laughlin_DE_EDA', 'Hybrid_Delta', 'Bandit_Physics']
HAMILTONIANS = ['TwoMode', 'BHM_MeanField', 'Entanglement']
GAMES        = ['Stackelberg', 'Lyapunov', 'Nash',
                'MultiAgent_Coop', 'ALS_QPSO', 'MultiAgent_Comp']

# ─────────────────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────────────────
class ImageFolderDataset(Dataset):
    def __init__(self, root_dir, transform):
        self.transform = transform
        self.samples   = []
        self.classes   = sorted([d for d in os.listdir(root_dir)
                                  if os.path.isdir(os.path.join(root_dir, d))])
        for idx, cls in enumerate(self.classes):
            cpath = os.path.join(root_dir, cls)
            for f in sorted(os.listdir(cpath)):
                if f.lower().endswith(('.png','.jpg','.jpeg')):
                    self.samples.append((os.path.join(cpath, f), idx))

    def __len__(self):  return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        return self.transform(Image.open(path).convert('RGB')), label


def get_mini_loader(dataset, n=N_IMAGES):
    """Stratified subset: n//2 from each class."""
    by_class = {}
    for i, (_, lbl) in enumerate(dataset.samples):
        by_class.setdefault(lbl, []).append(i)
    indices = []
    for lbl in sorted(by_class):
        indices += by_class[lbl][:n//2]
    return DataLoader(Subset(dataset, indices), batch_size=MINI_BATCH,
                      shuffle=True, drop_last=False)


raw_tf  = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor()])
eval_tf = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
                               transforms.Normalize(NORM_MEAN, NORM_STD)])

# ─────────────────────────────────────────────────────────────────────────────
# MODEL FACTORY
# ─────────────────────────────────────────────────────────────────────────────
def build_vit():
    m = models.vit_b_16()
    inf = m.heads.head.in_features
    m.heads.head = nn.Sequential(nn.Linear(inf,512), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(512,2))
    if os.path.exists(BASE_MODEL_PATH):
        m.load_state_dict(torch.load(BASE_MODEL_PATH, map_location=DEVICE))
    return m.to(DEVICE)


# ─────────────────────────────────────────────────────────────────────────────
# PHYSICS CLASSES  (same as train_robust_models.py — identical implementations)
# ─────────────────────────────────────────────────────────────────────────────
class TwoModeHamiltonianPhysics:
    def __init__(self, n_max=4, gamma_1=0.1, w=1.5, delta=0.095):
        self.n_max=n_max; self.gamma_1=gamma_1; self.w=w; self.delta=delta
        a_s = np.zeros((n_max+1,n_max+1),dtype=complex)
        for n in range(1,n_max+1): a_s[n-1,n]=np.sqrt(n)
        I=np.eye(n_max+1)
        self.a=np.kron(a_s,I); self.a_dag=self.a.conj().T
        self.b=np.kron(I,a_s); self.b_dag=self.b.conj().T

    def eigenspectrum(self):
        n_a=self.a_dag@self.a; n_b=self.b_dag@self.b
        H=(self.w*(n_a+n_b)-(self.gamma_1*self.delta/2)*np.sqrt(self.w)
           *(self.a@self.b+self.a_dag@self.b_dag))
        return np.linalg.eigh(H)[0].real

    def coupling_strength(self):
        return (self.gamma_1*self.delta/2)*np.sqrt(self.w)

    def frequency_weights(self, n_layers=12):
        evals=self.eigenspectrum(); pos=evals[evals>0][:n_layers]
        if len(pos)<n_layers:
            pos=np.pad(pos,(0,n_layers-len(pos)),
                       constant_values=pos[-1] if len(pos) else 1.0)
        w=pos/pos.sum()
        return torch.tensor(w,dtype=torch.float32,device=DEVICE)


class EntanglementPhysics:
    def __init__(self, gamma_1=0.1, w=1.5, delta=0.095):
        self.gamma_1=gamma_1; self.w=w; self.delta=delta

    def squeezing_at(self,t):
        return (self.gamma_1**2*self.w**2*self.delta*t)/(4*(1+self.w*t/2))

    def log_negativity_at(self,t):
        r=self.squeezing_at(t); f=0.5*np.cosh(2*r); h=0.5*np.sinh(2*r)
        sigma=np.array([[f,0,h,0],[0,f,0,-h],[h,0,f,0],[0,-h,0,f]])
        A=sigma[:2,:2]; B=sigma[2:,2:]; C=sigma[:2,2:]
        Δ=np.linalg.det(A)+np.linalg.det(B)-2*np.linalg.det(C)
        ds=np.linalg.det(sigma); disc=max(0.,Δ**2-4*ds)
        dm=np.sqrt(max(0.,(Δ-np.sqrt(disc))/2))
        return float(-np.log2(dm)) if dm<0.5 else 0.0

    def annealing_temperature(self,epoch,total):
        t=0.1+(epoch/max(total-1,1))*8.9
        return float(1.0+5.0*self.squeezing_at(t))

    def coupling_from_negativity(self,epoch,total):
        t=0.1+(epoch/max(total-1,1))*8.9
        return float(np.clip(0.1+self.log_negativity_at(t)*0.6,0.1,2.0))


class BHMMeanFieldPhysics:
    def __init__(self, n_sites=8, J=0.5, U=1.0, omega=0.5):
        self.n_sites=n_sites; self.J=J; self.U=U; self.omega=omega
        self.occ,self.H_hf=self._solve_hf()

    def _solve_hf(self,max_iter=50,tol=1e-6):
        occ=np.ones(self.n_sites)*0.5
        for _ in range(max_iter):
            diag=self.omega+4*self.U*occ; H=np.diag(diag)
            for i in range(self.n_sites-1): H[i,i+1]=H[i+1,i]=self.J
            _,evecs=np.linalg.eigh(H); n_f=self.n_sites//2
            psi=evecs[:,:n_f]; new_occ=np.sum(np.abs(psi)**2,axis=1)
            if np.max(np.abs(new_occ-occ))<tol: return new_occ,H
            occ=new_occ
        return occ,H

    def hopping_weight(self):  return float(self.J/(self.J+self.omega+1e-8))
    def onsite_weight(self):   return float(self.omega/(self.J+self.omega+1e-8))
    def lyapunov_weight(self): return float(np.mean(self.occ))


# ─────────────────────────────────────────────────────────────────────────────
# KOHN-SHAM SCORER
# ─────────────────────────────────────────────────────────────────────────────
class KohnShamScorer:
    def __init__(self, lc=0.01, ax=0.1): self.lc=lc; self.ax=ax

    def kinetic(self,d):
        if d.numel()<2: return torch.tensor(0.,device=d.device)
        return 0.5*((d[1:]-d[:-1])**2).mean()

    def hartree(self,d):
        return (self.lc/2.)*(d**2).sum()**2

    def exchange(self,d,rho_def=0.1):
        return -self.ax*(d.norm()/(d.numel()+1e-8))*rho_def

    def total(self,d,ce):
        return ce+self.kinetic(d)+self.hartree(d)+self.exchange(d)


# ─────────────────────────────────────────────────────────────────────────────
# LYAPUNOV MONITOR
# ─────────────────────────────────────────────────────────────────────────────
class LyapunovMonitor:
    def __init__(self): self.history=[]; self.A_star=None

    def record(self,A):
        if self.A_star is None: self.A_star=A.detach().clone()
        self.history.append((A.detach()-self.A_star).norm().item()**2)

    def is_decreasing(self):
        return len(self.history)<2 or self.history[-1]<=self.history[-2]+1e-6

    def decay_rate(self):
        if len(self.history)<3: return 0.0
        rs=[np.log(self.history[i]/self.history[i-1])
            for i in range(1,len(self.history))
            if self.history[i-1]>1e-10]
        return float(np.mean(rs)) if rs else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# REAL ENGINE IMPORTS
#
# All 6 files are imported directly from the working directory.
# Changes in the latest uploaded versions vs previous versions:
#
#   create_fgsm_pgd_atack_dataset.py
#       Now has a proper __main__ guard — safe to import directly.
#       Previously had NO guard and ran a full generation loop on import.
#       No sys.path trick needed any more.
#
#   create_hybrid_delta_potential_well_qpso_dataset.py
#       MODEL_PATH is now age_vit_baseline_model.pth (was age_vit_hamiltonian_
#       eqilibrium.pth). final_pred in the return tuple is now evaluated
#       against the same baseline model as everyone else.
#       SOURCE_FOLDER is now clean_balanced_dataset_3000 (was 800).
#       RESULTS_DIR is now hybrid_qpso_dataset_3000.
#
#   create_bandit_multi_physics_laughlin_delta_potential_dataset.py
#       SOURCE_FOLDER updated to clean_balanced_dataset_3000.
#
#   create_laughlin_qpso_dataset.py, create_laughlin_de_eda_qpso_dataset.py,
#   create_hybrid_delta_potential_well_qpso_dataset.py,
#   create_bandit_multi_physics_laughlin_delta_potential_dataset.py
#       Still run os.makedirs() at module level (outside __main__) — benign,
#       they only create empty output directories.
#
# Signature reference (unchanged):
#   ViTAttacker.pgd(images_raw, labels)
#       → raw [0,1] tensor  (normalises internally via self._norm)
#   VanillaQPSOAdversary.attack(image_path)
#       → (raw_tensor[0,1], y_orig_int, is_fooled_bool)
#   LaughlinQPSOAdversary.attack(image_path)
#       → (raw_tensor[0,1], y_orig_int, is_fooled_bool)
#   HybridLaughlinAdversary.attack(image_path)
#       → (raw_tensor[0,1], y_orig_int, is_fooled_bool)
#   HybridQPSOAdversary.attack(image_path)
#       → (denorm_tensor[0,1], y_orig_int, final_pred_int, conf_float)
#          Internally uses inference_transform (normalised input) and calls
#          denormalize() before returning — tensor is already in [0,1].
#          final_pred is now evaluated against baseline model (same as others).
#   BanditMultiPhysicsAdversary.attack(image_path)
#       → (raw_tensor[0,1], y_orig_int, is_fooled_bool)
# ─────────────────────────────────────────────────────────────────────────────
from create_fgsm_pgd_atack_dataset                                    import ViTAttacker
from create_delta_potential_well_qpso_dataset                         import VanillaQPSOAdversary
from create_laughlin_qpso_dataset                                     import LaughlinQPSOAdversary
from create_laughlin_de_eda_qpso_dataset                              import HybridLaughlinAdversary
from create_hybrid_delta_potential_well_qpso_dataset                  import HybridQPSOAdversary
from create_bandit_multi_physics_laughlin_delta_potential_dataset     import BanditMultiPhysicsAdversary

def _norm(x): return norm_only(x)


def _save_tmp_image(x_raw_single):
    """
    QPSO engines take a file path, not a tensor.
    Save one image to a temp file and return the path.
    Called once per batch item; the file is deleted after use.
    """
    import tempfile
    tmp = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
    path = tmp.name
    tmp.close()
    img_np = x_raw_single.squeeze(0).permute(1,2,0).cpu().numpy()
    img_np = (img_np * 255).clip(0, 255).astype('uint8')
    Image.fromarray(img_np).save(path)
    return path


def call_engine(engine_obj, engine_name, model, x_raw, y):
    """
    Unified interface: call any engine and return adv tensor in raw [0,1].

    ViTAttacker.pgd() takes a raw tensor directly and returns raw [0,1].

    All QPSO engines take a file path (they open images internally).
    We save the first image in the batch to a temp file, call attack(),
    and delete the file immediately afterwards.

    HybridQPSOAdversary is the only engine that applies its own
    inference_transform (normalised input) and calls denormalize() before
    returning — so result[0] is already a clean [0,1] pixel tensor.
    All other QPSO engines return raw [0,1] (x_raw + gbest, clamped).
    Both cases are handled identically below since both are already [0,1].

    NOTE (updated): HybridQPSOAdversary now uses age_vit_baseline_model.pth
    (same as all other engines). final_pred in result[2] is therefore
    evaluated against the same model being benchmarked — it can be trusted
    directly, unlike the previous version which used a different checkpoint.
    """
    if engine_name == 'FGSM_PGD':
        # pgd() takes raw [0,1] tensor, returns raw [0,1] tensor
        return engine_obj.pgd(x_raw, y).clamp(0, 1)

    # All QPSO variants take a file path → save first image in batch.
    # No torch.no_grad() wrapper — HybridQPSO needs active gradient context
    # for its internal backward() step. Caller must call model.zero_grad()
    # after this returns to clear any accumulated grads.
    path = _save_tmp_image(x_raw[:1])
    try:
        result = engine_obj.attack(path)
    finally:
        os.unlink(path)   # always delete temp file, even on exception

    # result[0] is the adversarial tensor for every engine.
    # HybridQPSO returns a denormalised [0,1] tensor (calls denormalize
    # internally). All others return raw [0,1]. Both are correctly in [0,1]
    # so the same clamp handles both without any special-casing.
    return result[0].to(DEVICE).clamp(0, 1)


# ─────────────────────────────────────────────────────────────────────────────
# ENGINE FACTORY
# Creates a lightweight engine instance for the test run.
# n_particles and iterations are reduced from production values so each
# 200-image mini-run completes in a reasonable time.
# ─────────────────────────────────────────────────────────────────────────────
def make_engine(engine_name, model):
    """Return an engine instance attached to `model`."""
    if engine_name == 'FGSM_PGD':
        return ViTAttacker(model, epsilon=0.03, alpha=0.01, iterations=10)
    elif engine_name == 'Vanilla_QPSO':
        return VanillaQPSOAdversary(model, n_particles=MINI_PART,
                                     iterations=MINI_ITER, epsilon=EPSILON)
    elif engine_name == 'Laughlin_QPSO':
        return LaughlinQPSOAdversary(model, n_particles=MINI_PART,
                                      iterations=MINI_ITER, epsilon=EPSILON)
    elif engine_name == 'Laughlin_DE_EDA':
        return HybridLaughlinAdversary(model, n_particles=MINI_PART,
                                        iterations=MINI_ITER, epsilon=EPSILON)
    elif engine_name == 'Hybrid_Delta':
        return HybridQPSOAdversary(model, n_particles=MINI_PART,
                                    iterations=MINI_ITER, epsilon=EPSILON)
    else:  # Bandit_Physics
        return BanditMultiPhysicsAdversary(model, n_particles=MINI_PART,
                                            iterations=MINI_ITER, epsilon=EPSILON)


# ─────────────────────────────────────────────────────────────────────────────
# COMBINATION LOSS BUILDER
# Builds a loss function from any (engine, hamiltonian, game) triple.
# The engine_obj is created once per combo and passed in — it holds state
# (bandit counts, Laughlin tables) that should persist across batches.
#
# BUG FIX (batch-size mismatch):
#   QPSO engines call attack(path) on ONE image at a time.
#   call_engine() saves x_raw[:1] and returns shape (1,3,224,224).
#   If loss_fn tried F.cross_entropy(model(x_adv), y) with y of shape (BATCH,)
#   it would crash: logits (1,2) vs targets (BATCH,).
#   Fix: for QPSO engines, loop over each image in the batch individually,
#   accumulate per-image losses, and average — matching how attack() works.
#   FGSM/PGD processes the full batch at once so it keeps the vectorised path.
# ─────────────────────────────────────────────────────────────────────────────
def build_combo_loss(engine_name, engine_obj, hamiltonian, game,
                     ham_obj, ks, lyap, epoch, epochs):
    """
    Returns a callable loss_fn(model, xr, y) → scalar tensor.
    engine_obj: pre-created attack engine instance (real, from import)
    """

    def _ham_term(model, out_c, out_a, la, delta_flat):
        """Compute Hamiltonian physics coupling term."""
        ks_val = ks.total(delta_flat, la)
        if isinstance(ham_obj, TwoModeHamiltonianPhysics):
            fw  = ham_obj.frequency_weights(n_layers=12)
            reg = torch.tensor(0., device=DEVICE)
            for i, blk in enumerate(model.encoder.layers[:12]):
                for p in blk.parameters():
                    if p.grad is not None:
                        reg = reg + fw[i] * p.grad.norm()
            return 0.01 * reg + ks_val
        elif isinstance(ham_obj, BHMMeanFieldPhysics):
            lw   = ham_obj.lyapunov_weight()
            pc   = F.softmax(out_c, 1).detach()
            pa   = F.softmax(out_a, 1)
            return ks_val + F.mse_loss(pa, pc) * lw
        else:  # EntanglementPhysics
            temp = ham_obj.annealing_temperature(epoch, epochs)
            return ks_val * float(np.clip(temp / 6.0, 0.5, 2.0))

    def _game_term(lc, ht, la, delta_flat):
        """Compute game-theory coupling term."""
        lyap.record(delta_flat)
        if game == 'Stackelberg':
            return 0.5*lc + 0.5*ht
        elif game == 'Lyapunov':
            v = 1.0 if lyap.is_decreasing() else 2.5
            return 0.5*lc + 0.5*ht*v
        elif game == 'Nash':
            exp = max(0., la.item() - lc.item())
            return 0.5*lc + 0.4*ht + 0.1*exp*0.3
        elif game == 'MultiAgent_Coop':
            bc = (float(ham_obj.coupling_strength())
                  if isinstance(ham_obj, TwoModeHamiltonianPhysics) else 0.05)
            return 0.5*lc + 0.4*ht + 0.1*(bc * delta_flat.norm())
        elif game == 'ALS_QPSO':
            h, o = ((ham_obj.hopping_weight(), ham_obj.onsite_weight())
                    if isinstance(ham_obj, BHMMeanFieldPhysics) else (0.5, 0.5))
            return 0.4*lc + 0.3*h*ht + 0.3*o*ht
        else:  # MultiAgent_Comp
            bc = (ham_obj.coupling_from_negativity(epoch, epochs)
                  if isinstance(ham_obj, EntanglementPhysics) else 0.5)
            return 0.5*lc + 0.4*ht + 0.1*(bc * delta_flat.norm())

    # ── FGSM/PGD: full-batch path (pgd takes the whole batch tensor) ──────────
    if engine_name == 'FGSM_PGD':
        def loss_fn(model, xr, y):
            x_adv = engine_obj.pgd(xr, y).clamp(0, 1).detach()
            model.train()
            out_c = model(_norm(xr));    lc = F.cross_entropy(out_c, y)
            out_a = model(_norm(x_adv)); la = F.cross_entropy(out_a, y)
            delta = (x_adv - xr).view(xr.size(0), -1).mean(0)
            ht    = _ham_term(model, out_c, out_a, la, delta)
            return _game_term(lc, ht, la, delta)
        return loss_fn

    # ── All QPSO engines: per-image loop (attack() is single-image only) ──────
    def loss_fn(model, xr, y):
        model.train()
        batch_losses = []
        for i in range(xr.size(0)):
            xi = xr[i:i+1]; yi = y[i:i+1]
            path = _save_tmp_image(xi)
            try:
                result = engine_obj.attack(path)
            finally:
                os.unlink(path)
            x_adv_i = result[0].to(DEVICE).clamp(0, 1)

            out_c = model(_norm(xi));      lc_i = F.cross_entropy(out_c, yi)
            out_a = model(_norm(x_adv_i)); la_i = F.cross_entropy(out_a, yi)
            delta = (x_adv_i - xi).view(1, -1).squeeze(0)
            ht    = _ham_term(model, out_c, out_a, la_i, delta)
            batch_losses.append(_game_term(lc_i, ht, la_i, delta))

        return torch.stack(batch_losses).mean()

    return loss_fn


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION HELPER
#
# BUG FIX (wrong accuracy measurement):
#   call_engine() returns shape (1,3,224,224) regardless of batch size.
#   Previous code: preds = model(_norm(xi)).argmax(1) → shape (1,)
#   Then: (preds == y).sum() where y.shape = (BATCH,)
#   PyTorch broadcasts (1,)==(BATCH,) — comparing preds[0] against ALL labels.
#   This produced systematically wrong accuracy (caused FGSM adv_acc=0.500).
#   Fix: FGSM uses full-batch eval (pgd processes all images at once).
#         QPSO engines loop per image and count each prediction individually.
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, engine_name, engine_obj, adv=False):
    """Returns accuracy (clean or adversarial) using the real engine."""
    model.eval()
    correct, total = 0, 0
    mean_t = torch.tensor(NORM_MEAN, device=DEVICE).view(1,3,1,1)
    std_t  = torch.tensor(NORM_STD,  device=DEVICE).view(1,3,1,1)

    for xn, y in loader:
        xn, y = xn.to(DEVICE), y.to(DEVICE)
        xr    = (xn * std_t + mean_t).clamp(0, 1)

        if not adv:
            preds = model(xn).argmax(1)
            correct += (preds == y).sum().item()
            total   += y.size(0)
            continue

        if engine_name == 'FGSM_PGD':
            # pgd() processes the whole batch — safe to vectorise
            with torch.enable_grad():
                xi = engine_obj.pgd(xr, y).clamp(0, 1)
            preds = model(_norm(xi)).argmax(1)
            correct += (preds == y).sum().item()
            total   += y.size(0)
        else:
            # QPSO engines: process each image individually to avoid shape mismatch
            for i in range(xr.size(0)):
                xi_single = xr[i:i+1]; yi_single = y[i:i+1]
                path = _save_tmp_image(xi_single)
                try:
                    # No no_grad wrapper — HybridQPSO needs gradient context internally.
                    # evaluate() is decorated @torch.no_grad() at the outer level,
                    # but attack() uses requires_grad_(True) on temp_x internally so
                    # it manages its own gradient context. The outer @no_grad on evaluate
                    # doesn't block attack()'s internal enable_grad context.
                    result = engine_obj.attack(path)
                finally:
                    os.unlink(path)
                x_adv_i = result[0].to(DEVICE).clamp(0, 1)
                pred_i  = model(_norm(x_adv_i)).argmax(1)
                correct += (pred_i == yi_single).sum().item()
                total   += 1

    return correct / max(total, 1)


# ─────────────────────────────────────────────────────────────────────────────
# SINGLE COMBINATION TEST
# ─────────────────────────────────────────────────────────────────────────────
def test_one_combo(engine, hamiltonian, game, train_loader, eval_loader):
    """
    Train for MINI_EPOCHS and return 5 metrics.
    Returns dict: adv_acc, clean_acc, loss_delta, lyapunov_rate, composite
    """
    model = build_vit().train()
    opt   = torch.optim.AdamW(model.parameters(), lr=LR_TEST, weight_decay=1e-4)

    # ── Real engine instance (imported from the original attack files) ────────
    engine_obj = make_engine(engine, model)

    # Instantiate physics object matching hamiltonian string
    if hamiltonian == 'TwoMode':
        ham_obj = TwoModeHamiltonianPhysics()
    elif hamiltonian == 'BHM_MeanField':
        ham_obj = BHMMeanFieldPhysics()
    else:
        ham_obj = EntanglementPhysics()

    ks   = KohnShamScorer()
    lyap = LyapunovMonitor()

    epoch_losses = []
    for ep in range(MINI_EPOCHS):
        loss_fn = build_combo_loss(engine, engine_obj, hamiltonian, game,
                                   ham_obj, ks, lyap, ep, MINI_EPOCHS)
        batch_losses = []
        for xn, y in train_loader:
            xn, y = xn.to(DEVICE), y.to(DEVICE)
            mean_t = torch.tensor(NORM_MEAN, device=DEVICE).view(1,3,1,1)
            std_t  = torch.tensor(NORM_STD,  device=DEVICE).view(1,3,1,1)
            xr     = (xn * std_t + mean_t).clamp(0, 1)
            opt.zero_grad()
            loss = loss_fn(model, xr, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            batch_losses.append(loss.item())
            del xn, y, xr, loss
            torch.cuda.empty_cache()
        epoch_losses.append(float(np.mean(batch_losses)))

    # Metrics — use the same engine_obj for fair adversarial evaluation
    adv_acc   = evaluate(model, eval_loader, engine, engine_obj, adv=True)
    clean_acc = evaluate(model, eval_loader, engine, engine_obj, adv=False)

    loss_delta = ((epoch_losses[0] - epoch_losses[-1]) /
                  (epoch_losses[0] + 1e-8))
    lyap_rate  = lyap.decay_rate()

    composite = (0.4*adv_acc + 0.3*clean_acc +
                 0.2*max(0., loss_delta) +
                 0.1*max(0., -lyap_rate))

    # Free VRAM — delete engine, model, physics objects
    del model, opt, engine_obj, ham_obj, ks, lyap
    gc.collect(); torch.cuda.empty_cache(); gc.collect()

    return {
        'adv_acc':      round(adv_acc, 4),
        'clean_acc':    round(clean_acc, 4),
        'loss_delta':   round(loss_delta, 4),
        'lyapunov_rate':round(lyap_rate, 4),
        'epoch_losses': epoch_losses,
        'composite':    round(composite, 4),
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN GRID SEARCH
# ─────────────────────────────────────────────────────────────────────────────
def run_grid_search():
    print("\n" + "█"*72)
    print("█" + " "*18 + "COMBINATION GRID-SEARCH TEST" + " "*24 + "█")
    print("█"*72)
    print(f"  Engines: {len(ENGINES)}  |  Hamiltonians: {len(HAMILTONIANS)}"
          f"  |  Games: {len(GAMES)}")
    print(f"  Total combos: {len(ENGINES)*len(HAMILTONIANS)*len(GAMES)}"
          f"  |  Images/combo: {N_IMAGES}  |  Epochs/combo: {MINI_EPOCHS}")
    print(f"  Device: {DEVICE}\n")

    # ── Cache version guard ───────────────────────────────────────────────────
    # Previous run had two bugs:
    #   Bug 1: QPSO loss_fn received x_adv shape (1,...) vs y shape (BATCH,) → crash
    #   Bug 2: evaluate() compared preds (1,) vs y (BATCH,) via broadcasting → wrong accuracy
    # Results from that run are invalid. We embed a version tag in the JSON and
    # automatically delete any cache that lacks it so the run starts fresh.
    CACHE_VERSION = "v2_batch_fix"

    if os.path.exists(RESULTS_JSON):
        with open(RESULTS_JSON) as f:
            existing = json.load(f)
        if existing.get("__version__") != CACHE_VERSION:
            print(f"⚠️  Old cache detected (version={existing.get('__version__', 'v1')}).")
            print(f"   Previous results are INVALID — contained batch-size bugs.")
            print(f"   Deleting cache and starting fresh.\n")
            os.remove(RESULTS_JSON)
            all_results = {}
        else:
            all_results = {k: v for k, v in existing.items() if not k.startswith("__")}
            print(f"📂  Resuming v2 run — {len(all_results)} valid combos already done.\n")
    else:
        all_results = {}

    # Build dataset once
    raw_only = transforms.Compose([transforms.Resize((224,224)),
                                    transforms.ToTensor(),
                                    transforms.Normalize(NORM_MEAN, NORM_STD)])
    dataset      = ImageFolderDataset(CLEAN_DATA_DIR, raw_only)
    train_loader = get_mini_loader(dataset, N_IMAGES)
    eval_loader  = get_mini_loader(dataset, N_IMAGES)

    total      = len(ENGINES) * len(HAMILTONIANS) * len(GAMES)
    done       = 0
    engine_t0  = time.time()

    for engine in ENGINES:
        engine_start = time.time()
        combos_this_engine = len(HAMILTONIANS) * len(GAMES)
        engine_done  = 0

        print(f"\n{'─'*70}")
        print(f"🔧  ENGINE: {engine}  ({combos_this_engine} combos)")
        print(f"{'─'*70}")

        for hamiltonian in HAMILTONIANS:
            for game in GAMES:
                key = f"{engine}__{hamiltonian}__{game}"
                if key in all_results:
                    done         += 1
                    engine_done  += 1
                    print(f"  ⏭  [{done:3d}/{total}] {HAM_SHORT[hamiltonian]:<9}"
                          f"× {GAME_SHORT[game]:<10}  (cached)")
                    continue

                t0 = time.time()
                print(f"  🔬 [{done+1:3d}/{total}]  "
                      f"{HAM_SHORT[hamiltonian]:<9}× {GAME_SHORT[game]:<10}",
                      end=' ', flush=True)
                try:
                    metrics = test_one_combo(engine, hamiltonian, game,
                                              train_loader, eval_loader)
                    elapsed = time.time() - t0
                    print(f"adv={metrics['adv_acc']:.3f}  "
                          f"clean={metrics['clean_acc']:.3f}  "
                          f"Δloss={metrics['loss_delta']:+.3f}  "
                          f"lya={metrics['lyapunov_rate']:+.3f}  "
                          f"✦{metrics['composite']:.3f}  "
                          f"({elapsed:.0f}s)")
                except Exception as ex:
                    print(f"  ⚠️  ERROR: {ex}")
                    metrics = {
                        'adv_acc': 0.0, 'clean_acc': 0.0,
                        'loss_delta': 0.0, 'lyapunov_rate': 0.0,
                        'epoch_losses': [0.0] * MINI_EPOCHS,
                        'composite': 0.0,
                    }
                    # Full VRAM recovery on error
                    gc.collect()
                    torch.cuda.empty_cache()
                    gc.collect()

                all_results[key] = metrics
                done        += 1
                engine_done += 1

                # ── Save after EVERY individual combo (with version tag) ──────
                # Ensures a crash loses at most one combo, not one engine.
                # Version tag lets the cache guard above detect stale results.
                with open(RESULTS_JSON, 'w') as f:
                    json.dump({"__version__": CACHE_VERSION, **all_results},
                              f, indent=2)

        # ── Per-engine summary + explicit VRAM flush ──────────────────────────
        # Even though test_one_combo() already cleans itself, there can be
        # residual allocator fragmentation after 18 consecutive model loads.
        # An explicit flush here resets the CUDA allocator before the next engine.
        gc.collect()
        torch.cuda.empty_cache()
        gc.collect()

        # Print per-engine leaderboard
        engine_results = {
            k: v for k, v in all_results.items() if k.startswith(engine + '__')
        }
        if engine_results:
            best_key    = max(engine_results, key=lambda k: engine_results[k]['composite'])
            best_h, best_g = best_key.split('__')[1], best_key.split('__')[2]
            best_score  = engine_results[best_key]['composite']
            worst_key   = min(engine_results, key=lambda k: engine_results[k]['composite'])
            worst_score = engine_results[worst_key]['composite']
            engine_elapsed = time.time() - engine_start

            print(f"\n  📊 ENGINE SUMMARY: {engine}")
            print(f"     Combos run   : {engine_done}")
            print(f"     Best  combo  : {HAM_SHORT[best_h]} × {GAME_SHORT[best_g]}"
                  f"  → composite {best_score:.4f}")
            print(f"     Worst combo  : composite {worst_score:.4f}")
            print(f"     Score range  : {worst_score:.4f} – {best_score:.4f}"
                  f"  (spread {best_score-worst_score:.4f})")
            print(f"     Engine time  : {engine_elapsed/60:.1f} min")
            print(f"     🧹 VRAM flushed after {engine}\n")

    total_elapsed = time.time() - engine_t0
    print(f"\n✅  Grid search complete — {len(all_results)}/{total} combos saved.")
    print(f"   Total time: {total_elapsed/60:.1f} min ({total_elapsed/3600:.2f} h)")
    return all_results


# ─────────────────────────────────────────────────────────────────────────────
# ANALYSIS — find best combo per engine
# ─────────────────────────────────────────────────────────────────────────────
def analyse_results(all_results):
    rows = []
    for key, m in all_results.items():
        engine, ham, game = key.split('__')
        rows.append({'engine':engine, 'hamiltonian':ham, 'game':game,
                     **{k:v for k,v in m.items() if k!='epoch_losses'}})
    df = pd.DataFrame(rows)

    # Best combo per engine
    best = df.loc[df.groupby('engine')['composite'].idxmax()].reset_index(drop=True)
    best.to_csv(SUMMARY_CSV, index=False)
    print(f"\n📊  Best combos per engine saved → {SUMMARY_CSV}")
    print(best[['engine','hamiltonian','game','composite',
                'adv_acc','clean_acc','loss_delta','lyapunov_rate']].to_string(index=False))
    return df, best


# ─────────────────────────────────────────────────────────────────────────────
# PLOTTING — 7 comprehensive figures
# ─────────────────────────────────────────────────────────────────────────────
COLORS = {
    'FGSM_PGD':       '#4C72B0',
    'Vanilla_QPSO':   '#DD8452',
    'Laughlin_QPSO':  '#55A868',
    'Laughlin_DE_EDA':'#C44E52',
    'Hybrid_Delta':   '#8172B2',
    'Bandit_Physics': '#937860',
}

HAM_SHORT  = {'TwoMode':'2-Mode', 'BHM_MeanField':'BHM-MF', 'Entanglement':'Entangle'}
GAME_SHORT = {'Stackelberg':'Stack.', 'Lyapunov':'Lyapun.',
              'Nash':'Nash', 'MultiAgent_Coop':'MA-Coop',
              'ALS_QPSO':'ALS-Q', 'MultiAgent_Comp':'MA-Comp'}


def plot_heatmaps(df, all_results):
    """Figure 1 — 6 sub-plots (one per engine): 3×6 heatmap Ham × Game."""
    print("  📈 Generating heatmaps...")
    for engine in ENGINES:
        sub = df[df['engine']==engine]
        matrix = np.zeros((len(HAMILTONIANS), len(GAMES)))
        for i, h in enumerate(HAMILTONIANS):
            for j, g in enumerate(GAMES):
                row = sub[(sub['hamiltonian']==h) & (sub['game']==g)]
                matrix[i,j] = row['composite'].values[0] if len(row) else 0

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        metrics_to_plot = ['composite', 'adv_acc', 'clean_acc']
        metric_labels   = ['Composite Score', 'Adversarial Accuracy', 'Clean Accuracy']

        for ax, metric, label in zip(axes, metrics_to_plot, metric_labels):
            mat = np.zeros((len(HAMILTONIANS), len(GAMES)))
            for i, h in enumerate(HAMILTONIANS):
                for j, g in enumerate(GAMES):
                    row = sub[(sub['hamiltonian']==h) & (sub['game']==g)]
                    mat[i,j] = row[metric].values[0] if len(row) else 0
            im = ax.imshow(mat, cmap='YlOrRd', aspect='auto',
                            vmin=mat.min()-0.01, vmax=mat.max()+0.01)
            ax.set_xticks(range(len(GAMES)))
            ax.set_xticklabels([GAME_SHORT[g] for g in GAMES], rotation=40, ha='right', fontsize=9)
            ax.set_yticks(range(len(HAMILTONIANS)))
            ax.set_yticklabels([HAM_SHORT[h] for h in HAMILTONIANS], fontsize=9)
            ax.set_title(label, fontsize=11, fontweight='bold')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            # Annotate cells
            for i in range(len(HAMILTONIANS)):
                for j in range(len(GAMES)):
                    ax.text(j, i, f"{mat[i,j]:.3f}", ha='center', va='center',
                            fontsize=7.5,
                            color='white' if mat[i,j]>mat.mean() else 'black')
            # Highlight winner
            best_i, best_j = np.unravel_index(mat.argmax(), mat.shape)
            ax.add_patch(plt.Rectangle((best_j-0.5, best_i-0.5), 1, 1,
                                        fill=False, edgecolor='blue', linewidth=2.5))

        fig.suptitle(f"Engine: {engine}  —  Hamiltonian × Game Combination Scores",
                     fontsize=13, fontweight='bold', y=1.01)
        plt.tight_layout()
        fname = os.path.join(PLOTS_DIR, f"engine_{engine}_heatmap.png")
        plt.savefig(fname, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"     Saved {fname}")


def plot_rank_bar(df):
    """Figure 2 — grouped bar chart: composite score for all 18 combos per engine."""
    print("  📈 Generating rank bar chart...")
    n_combos = len(HAMILTONIANS) * len(GAMES)
    x        = np.arange(n_combos)
    combo_labels = [f"{HAM_SHORT[h]}\n{GAME_SHORT[g]}"
                    for h in HAMILTONIANS for g in GAMES]

    fig, axes = plt.subplots(3, 2, figsize=(18, 14))
    axes = axes.flatten()

    for ax, engine in zip(axes, ENGINES):
        sub    = df[df['engine']==engine]
        scores = []
        colors_bar = []
        for h in HAMILTONIANS:
            for g in GAMES:
                row = sub[(sub['hamiltonian']==h)&(sub['game']==g)]
                scores.append(row['composite'].values[0] if len(row) else 0)

        # Colour bars: best = green, worst = red, rest = engine colour
        max_s, min_s = max(scores), min(scores)
        for s in scores:
            if s == max_s:   colors_bar.append('#2ecc71')
            elif s == min_s: colors_bar.append('#e74c3c')
            else:            colors_bar.append(COLORS[engine])

        bars = ax.bar(x, scores, color=colors_bar, width=0.75, edgecolor='white')
        ax.set_xticks(x); ax.set_xticklabels(combo_labels, fontsize=7, rotation=45, ha='right')
        ax.set_ylabel('Composite Score', fontsize=9)
        ax.set_title(f'{engine}', fontsize=11, fontweight='bold',
                     color=COLORS[engine])
        ax.set_ylim(max(0, min(scores)-0.05), min(1, max(scores)+0.05))
        ax.axhline(np.mean(scores), color='gray', linestyle='--', linewidth=1,
                   label=f'Mean={np.mean(scores):.3f}')
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.3)

        # Annotate best
        best_idx = int(np.argmax(scores))
        ax.text(best_idx, scores[best_idx]+0.002, f"★{scores[best_idx]:.3f}",
                ha='center', fontsize=8, fontweight='bold', color='#2ecc71')

    plt.suptitle("All 18 Combinations per Engine — Composite Score\n"
                 "(Green=Best, Red=Worst for each engine)", fontsize=13, y=1.01)
    plt.tight_layout()
    fname = os.path.join(PLOTS_DIR, "rank_bar_all_engines.png")
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"     Saved {fname}")


def plot_radar(best_df):
    """Figure 3 — radar chart comparing the 6 winning combinations."""
    print("  📈 Generating radar chart...")
    metrics_list = ['adv_acc', 'clean_acc', 'loss_delta', 'lyapunov_rate']
    labels       = ['Adv Accuracy', 'Clean Accuracy', 'Loss Drop', 'Lyapunov Decay']
    N            = len(metrics_list)
    angles       = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles      += angles[:1]

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))

    for _, row in best_df.iterrows():
        engine = row['engine']
        vals   = []
        for m in metrics_list:
            v = float(row[m])
            if m == 'lyapunov_rate':
                v = float(np.clip(-v, 0, 1))   # negative rate is good; flip sign
            vals.append(float(np.clip(v, 0, 1)))
        vals += vals[:1]
        ax.plot(angles, vals, color=COLORS[engine], linewidth=2.0, label=engine)
        ax.fill(angles, vals, color=COLORS[engine], alpha=0.12)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.set_yticklabels(['0.2','0.4','0.6','0.8'], fontsize=8)
    ax.grid(True, alpha=0.4)
    ax.set_title("Best Combination per Engine — Multi-Metric Radar",
                 fontsize=13, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15), fontsize=10)
    plt.tight_layout()
    fname = os.path.join(PLOTS_DIR, "radar_best_combos.png")
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"     Saved {fname}")


def plot_lyapunov_convergence(all_results, best_df):
    """Figure 4 — Lyapunov V(t) simulated for best combo of each engine."""
    print("  📈 Generating Lyapunov convergence curves...")
    fig, ax = plt.subplots(figsize=(10, 6))

    epochs_axis = np.arange(1, MINI_EPOCHS+1)
    for _, row in best_df.iterrows():
        engine = row['engine']; h = row['hamiltonian']; g = row['game']
        key    = f"{engine}__{h}__{g}"
        if key not in all_results: continue
        el     = all_results[key].get('epoch_losses', [0]*MINI_EPOCHS)
        # Normalise loss trajectory as V(t) proxy
        v0     = el[0] if el[0]>0 else 1.0
        v_norm = [e/v0 for e in el]
        ax.plot(epochs_axis, v_norm[:MINI_EPOCHS],
                color=COLORS[engine], linewidth=2.5, marker='o', markersize=6,
                label=f"{engine}\n({HAM_SHORT[h]},{GAME_SHORT[g]})")

    ax.axhline(1.0, color='gray', linestyle=':', linewidth=1, label='V(0) baseline')
    ax.set_xlabel('Training Epoch', fontsize=12)
    ax.set_ylabel('Normalised Loss V(t) / V(0)', fontsize=12)
    ax.set_title('Lyapunov Proxy — Loss Convergence for Best Combo per Engine',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=8, loc='upper right', ncol=2)
    ax.grid(alpha=0.3)
    ax.set_xticks(epochs_axis)
    plt.tight_layout()
    fname = os.path.join(PLOTS_DIR, "lyapunov_convergence.png")
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"     Saved {fname}")


def plot_ks_energy_breakdown(all_results, best_df):
    """Figure 5 — stacked bar showing KS component magnitudes for best combos."""
    print("  📈 Generating KS energy breakdown...")
    # We estimate each KS term from loss_delta as a proxy
    # T ∝ loss_delta (smoothness signal)
    # V_H ∝ |lyapunov_rate| (perturbation size)
    # E_xc ∝ adv_acc (attacker-defender coupling effectiveness)
    # CE ∝ 1 - adv_acc (base adversarial loss)

    engines_list = best_df['engine'].tolist()
    T_vals, VH_vals, Exc_vals, CE_vals = [], [], [], []

    for _, row in best_df.iterrows():
        ld  = float(max(0, row['loss_delta']))
        lr  = float(abs(row['lyapunov_rate']))
        aa  = float(row['adv_acc'])
        T_vals.append(ld*0.3);  VH_vals.append(lr*0.2)
        Exc_vals.append(aa*0.2); CE_vals.append((1-aa)*0.3)

    x   = np.arange(len(engines_list))
    w   = 0.55
    fig, ax = plt.subplots(figsize=(12, 6))
    b1  = ax.bar(x, CE_vals,  w, label='CE (base adv. loss)',   color='#3498db')
    b2  = ax.bar(x, T_vals,   w, bottom=CE_vals, label='T (kinetic — smoothness)', color='#e67e22')
    bot2 = [a+b for a,b in zip(CE_vals, T_vals)]
    b3  = ax.bar(x, VH_vals,  w, bottom=bot2, label='V_H (Hartree — size cost)', color='#e74c3c')
    bot3 = [a+b for a,b in zip(bot2, VH_vals)]
    b4  = ax.bar(x, Exc_vals, w, bottom=bot3, label='E_xc (exchange-corr.)', color='#2ecc71')

    ax.set_xticks(x)
    ax.set_xticklabels([f"{e}\n({HAM_SHORT[best_df[best_df['engine']==e]['hamiltonian'].values[0]]})"
                        for e in engines_list], fontsize=9, rotation=20, ha='right')
    ax.set_ylabel('KS Energy Component (normalised)', fontsize=11)
    ax.set_title('Kohn-Sham Energy Breakdown for Best Combo per Engine',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    fname = os.path.join(PLOTS_DIR, "ks_energy_breakdown.png")
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"     Saved {fname}")


def plot_metric_scatter(df):
    """Figure 6 — scatter: adv_acc vs clean_acc, coloured by engine, sized by composite."""
    print("  📈 Generating metric scatter plot...")
    fig, ax = plt.subplots(figsize=(10, 7))
    for engine in ENGINES:
        sub = df[df['engine']==engine]
        sizes = sub['composite'].values * 800 + 50
        ax.scatter(sub['clean_acc'], sub['adv_acc'],
                   c=COLORS[engine], s=sizes, alpha=0.65,
                   label=engine, edgecolors='white', linewidths=0.5)

    ax.set_xlabel('Clean Accuracy (after training)', fontsize=12)
    ax.set_ylabel('Adversarial Accuracy (after training)', fontsize=12)
    ax.set_title('All 108 Combos — Clean vs Adversarial Accuracy\n'
                 '(bubble size = composite score)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(alpha=0.3)
    # Ideal region annotation
    ax.axhline(0.5, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    ax.axvline(0.9, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    ax.text(0.91, 0.51, "Ideal\nregion", fontsize=9, color='gray', alpha=0.7)
    plt.tight_layout()
    fname = os.path.join(PLOTS_DIR, "metric_scatter.png")
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"     Saved {fname}")


def plot_hamiltonian_vs_game_bars(df):
    """Figure 7 — marginal comparison: avg score per Hamiltonian and per Game."""
    print("  📈 Generating marginal comparison bars...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: average composite per Hamiltonian (across all engines and games)
    ax = axes[0]
    ham_means  = {h: df[df['hamiltonian']==h]['composite'].mean() for h in HAMILTONIANS}
    ham_stds   = {h: df[df['hamiltonian']==h]['composite'].std()  for h in HAMILTONIANS}
    x = np.arange(len(HAMILTONIANS))
    bars = ax.bar(x, [ham_means[h] for h in HAMILTONIANS],
                  yerr=[ham_stds[h]  for h in HAMILTONIANS],
                  color=['#4C72B0','#DD8452','#55A868'], width=0.55,
                  capsize=5, edgecolor='white')
    ax.set_xticks(x)
    ax.set_xticklabels([HAM_SHORT[h] for h in HAMILTONIANS], fontsize=11)
    ax.set_ylabel('Mean Composite Score ± Std', fontsize=11)
    ax.set_title('Average Score by Hamiltonian\n(across all engines & games)',
                 fontsize=11, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    for bar, h in zip(bars, HAMILTONIANS):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+ham_stds[h]+0.002,
                f"{ham_means[h]:.3f}", ha='center', fontsize=10, fontweight='bold')

    # Right: average composite per Game
    ax = axes[1]
    game_means = {g: df[df['game']==g]['composite'].mean() for g in GAMES}
    game_stds  = {g: df[df['game']==g]['composite'].std()  for g in GAMES}
    x = np.arange(len(GAMES))
    clrs = ['#4C72B0','#DD8452','#55A868','#C44E52','#8172B2','#937860']
    bars2 = ax.bar(x, [game_means[g] for g in GAMES],
                   yerr=[game_stds[g]  for g in GAMES],
                   color=clrs, width=0.6, capsize=5, edgecolor='white')
    ax.set_xticks(x)
    ax.set_xticklabels([GAME_SHORT[g] for g in GAMES], fontsize=10, rotation=20, ha='right')
    ax.set_ylabel('Mean Composite Score ± Std', fontsize=11)
    ax.set_title('Average Score by Game Theory\n(across all engines & Hamiltonians)',
                 fontsize=11, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    for bar, g in zip(bars2, GAMES):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+game_stds[g]+0.002,
                f"{game_means[g]:.3f}", ha='center', fontsize=9, fontweight='bold')

    plt.suptitle("Marginal Contribution: Which Hamiltonian / Game works best overall?",
                 fontsize=12, y=1.02)
    plt.tight_layout()
    fname = os.path.join(PLOTS_DIR, "hamiltonian_vs_game_bars.png")
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"     Saved {fname}")


# ─────────────────────────────────────────────────────────────────────────────
# PRINT DECISION TABLE
# ─────────────────────────────────────────────────────────────────────────────
def print_decision_table(best_df):
    print("\n" + "="*80)
    print("FINAL DECISION — BEST (HAMILTONIAN × GAME) PER ENGINE")
    print("="*80)
    print(f"{'Engine':<20} {'Hamiltonian':<16} {'Game':<22} "
          f"{'Composite':>10} {'AdvAcc':>8} {'CleanAcc':>9} {'Recommended?':>13}")
    print("-"*80)

    # Original choices from train_robust_models.py
    original = {
        'FGSM_PGD':        ('TwoMode',      'Stackelberg'),
        'Vanilla_QPSO':    ('BHM_MeanField', 'Lyapunov'),
        'Laughlin_QPSO':   ('Entanglement',  'Nash'),
        'Laughlin_DE_EDA': ('TwoMode',       'MultiAgent_Coop'),
        'Hybrid_Delta':    ('BHM_MeanField', 'ALS_QPSO'),
        'Bandit_Physics':  ('Entanglement',  'MultiAgent_Comp'),
    }

    for _, row in best_df.iterrows():
        engine = row['engine']
        orig_h, orig_g = original[engine]
        is_original = (row['hamiltonian']==orig_h and row['game']==orig_g)
        tag = "✅ Original" if is_original else "🔁 Updated"
        print(f"{engine:<20} {HAM_SHORT[row['hamiltonian']]:<16} "
              f"{GAME_SHORT[row['game']]:<22} "
              f"{row['composite']:>10.4f} {row['adv_acc']:>8.4f} "
              f"{row['clean_acc']:>9.4f} {tag:>13}")
    print("="*80)
    print("\nIf 'Updated', the grid search found a better combo than the original choice.")
    print("Use the Updated combo in train_robust_models.py if composite is significantly higher.\n")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    # Step 1: Grid search
    all_results = run_grid_search()

    # Step 2: Analysis
    print("\n" + "─"*50)
    print("ANALYSING RESULTS")
    print("─"*50)
    df, best_df = analyse_results(all_results)

    # Step 3: All 7 plots
    print("\n" + "─"*50)
    print("GENERATING PLOTS")
    print("─"*50)
    plot_heatmaps(df, all_results)
    plot_rank_bar(df)
    plot_radar(best_df)
    plot_lyapunov_convergence(all_results, best_df)
    plot_ks_energy_breakdown(all_results, best_df)
    plot_metric_scatter(df)
    plot_hamiltonian_vs_game_bars(df)

    # Step 4: Decision table
    print_decision_table(best_df)

    print("="*80)
    print("ALL OUTPUTS SAVED")
    print("="*80)
    print(f"  Raw results  → {RESULTS_JSON}")
    print(f"  Best combos  → {SUMMARY_CSV}")
    print(f"  Plots        → {PLOTS_DIR}/")
    print(f"    1. engine_*_heatmap.png      (3×6 Ham×Game scores per engine)")
    print(f"    2. rank_bar_all_engines.png  (all 18 combos ranked per engine)")
    print(f"    3. radar_best_combos.png     (multi-metric radar for winners)")
    print(f"    4. lyapunov_convergence.png  (V(t) loss curves for best combos)")
    print(f"    5. ks_energy_breakdown.png   (KS component analysis)")
    print(f"    6. metric_scatter.png        (clean vs adv accuracy bubble plot)")
    print(f"    7. hamiltonian_vs_game_bars.png (marginal contribution analysis)")
    print()
    print("Next step: if any 'Updated' combos appear in the decision table,")
    print("update the corresponding engine in train_robust_models.py and run it")
    print("on the full 3000-image dataset.")


if __name__ == "__main__":
    main()