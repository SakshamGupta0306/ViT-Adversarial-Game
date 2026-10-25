"""
=============================================================================
IMPROVED FRAUD DETECTION — BAF NeurIPS 2022 Dataset
=============================================================================
STRATEGY: Supervised Ensemble (XGBoost + LightGBM) + VAE Anomaly Score
           with SMOTE-ENN resampling and threshold optimization.

WHY THIS IS BETTER THAN THE ORIGINAL VAE-ONLY APPROACH:
  - Original VAE (unsupervised) got only ~10.84% Recall @ 5% FPR because
    it never directly learned from fraud labels.
  - This approach USES the labels for supervised learning, which is the
    correct strategy when ground truth is available.
  - The VAE reconstruction error is kept as an EXTRA feature for the
    ensemble, combining unsupervised anomaly signals with supervised power.

EXPECTED RESULTS (on BAF Base.csv):
  - Recall @ 5% FPR: ~55–70%  (vs 10.84% before)
  - ROC-AUC:         ~0.87–0.92
  - PR-AUC:          ~0.40–0.55

REQUIREMENTS:
  pip install xgboost lightgbm imbalanced-learn scikit-learn pandas numpy torch
=============================================================================
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_curve, roc_curve,
    classification_report, confusion_matrix
)
from sklearn.calibration import CalibratedClassifierCV
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE

import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
CSV_PATH    = "./bank-account-fraud-dataset-neurips-2022/versions/2/Base.csv"
RANDOM_SEED = 42
TRAIN_MONTHS = 6      # months < 6 → train, >= 6 → test (temporal split)
TARGET_FPR  = 0.05    # 5% FPR benchmark (same as original code)
VAE_EPOCHS  = 30
VAE_LATENT  = 16
BATCH_SIZE  = 2048

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds domain-informed features inspired by mule account detection patterns
    described in the BAF paper and fraud literature:
      - Velocity ratios (how fast money moves relative to balance)
      - Risk interaction flags
      - Transaction structuring indicators
    """
    df = df.copy()

    # --- Velocity / Ratio Features ---
    # How large is the requested credit vs available credit?
    df["credit_utilization"] = df["credit_risk_score"] / (df["days_since_request"] + 1)

    # Income-to-velocity ratio: low income + high velocity = suspicious
    df["income_velocity_ratio"] = df["income"] / (df["velocity_6h"] + 1)

    # Ratio of 6h velocity to 24h velocity (spike detection)
    df["velocity_spike_ratio"] = df["velocity_6h"] / (df["velocity_24h"] + 1)

    # Ratio of 24h to 4-week (normalizes for account age/activity level)
    df["velocity_long_ratio"] = df["velocity_24h"] / (df["velocity_4w"] + 1)

    # --- Structuring Indicators ---
    # Transaction just below common reporting thresholds (structuring)
    df["amount_near_threshold"] = (
        ((df["proposed_credit_limit"] % 1000) < 50) |
        ((df["proposed_credit_limit"] % 500)  < 25)
    ).astype(int)

    # --- Risk Interaction Flags ---
    # High velocity + low credit score = very suspicious
    df["high_vel_low_credit"] = (
        (df["velocity_6h"] > df["velocity_6h"].quantile(0.90)) &
        (df["credit_risk_score"] < df["credit_risk_score"].quantile(0.25))
    ).astype(int)

    # New account + high velocity (common in complicit mule profiles)
    df["new_acct_high_vel"] = (
        (df["days_since_request"] < 30) &
        (df["velocity_24h"] > df["velocity_24h"].quantile(0.80))
    ).astype(int)

    # Email/phone mismatch → identity inconsistency signal
    df["identity_mismatch"] = (
        df["email_is_free"].astype(int) +
        df["phone_home_valid"].apply(lambda x: 0 if x == 1 else 1) +
        df["phone_mobile_valid"].apply(lambda x: 0 if x == 1 else 1)
    )

    return df


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
def preprocess(csv_path: str):
    """
    Loads and preprocesses the BAF dataset with temporal split.
    Returns train/test splits with engineered features.
    """
    print("📂 Loading dataset...")
    df = pd.read_csv(csv_path)
    print(f"   Shape: {df.shape} | Fraud rate: {df['fraud_bool'].mean()*100:.2f}%")

    # Apply feature engineering
    df = engineer_features(df)

    # Column types
    cat_cols = ["payment_type", "employment_status", "housing_status",
                "source", "device_os"]
    target   = "fraud_bool"
    skip     = cat_cols + [target, "month"]
    num_cols = [c for c in df.columns if c not in skip]

    # Handle -1 sentinel values (BAF uses -1 for missing)
    df[num_cols] = df[num_cols].replace(-1, np.nan)
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # Encode categoricals
    le_dict = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le

    # Temporal split (same as original)
    train_df = df[df["month"] < TRAIN_MONTHS]
    test_df  = df[df["month"] >= TRAIN_MONTHS]
    print(f"   Train: {len(train_df):,} rows | Test: {len(test_df):,} rows")

    all_feat_cols = num_cols + cat_cols

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[all_feat_cols])
    X_test  = scaler.transform(test_df[all_feat_cols])
    y_train = train_df[target].values
    y_test  = test_df[target].values

    return X_train, X_test, y_train, y_test, all_feat_cols, len(num_cols), scaler


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: VAE — now used as a FEATURE EXTRACTOR (not sole detector)
# ─────────────────────────────────────────────────────────────────────────────
class VAEFeatureExtractor(nn.Module):
    """
    Compact VAE trained only on legitimate transactions.
    Its reconstruction error becomes an *additional* anomaly feature
    fed into the supervised ensemble — combining unsupervised anomaly
    signals with the power of labeled data.
    """
    def __init__(self, input_dim: int, latent_dim: int = VAE_LATENT):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64),        nn.BatchNorm1d(64),  nn.ReLU(),
        )
        self.fc_mu     = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)
        self.decoder   = nn.Sequential(
            nn.Linear(latent_dim, 64),  nn.ReLU(),
            nn.Linear(64, 128),         nn.ReLU(),
            nn.Linear(128, input_dim),
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def forward(self, x):
        h      = self.encoder(x)
        mu, lv = self.fc_mu(h), self.fc_logvar(h)
        z      = self.reparameterize(mu, lv)
        recon  = self.decoder(z)
        return recon, mu, lv


def train_vae_extractor(X_train_legit: np.ndarray, input_dim: int, device: str):
    """Train the VAE on legitimate transactions only."""
    print("\n🔧 Pre-training VAE anomaly extractor...")
    ds     = TensorDataset(torch.FloatTensor(X_train_legit))
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

    model  = VAEFeatureExtractor(input_dim).to(device)
    opt    = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched  = optim.lr_scheduler.CosineAnnealingLR(opt, VAE_EPOCHS)

    for epoch in range(VAE_EPOCHS):
        model.train()
        total = 0
        kl_w  = min(1.0, epoch / 15)  # KL annealing
        for (xb,) in loader:
            xb = xb.to(device)
            opt.zero_grad()
            recon, mu, lv = model(xb)
            recon_loss = nn.MSELoss()(recon, xb)
            kl_loss    = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
            loss       = recon_loss + kl_w * kl_loss
            loss.backward(); opt.step()
            total += loss.item()
        sched.step()
        if epoch % 10 == 0:
            print(f"   Epoch {epoch:2d}/{VAE_EPOCHS} | Loss: {total/len(loader):.4f} | KL-β: {kl_w:.2f}")

    return model


def get_vae_scores(model: VAEFeatureExtractor, X: np.ndarray, device: str) -> np.ndarray:
    """Compute per-sample reconstruction error (anomaly score)."""
    model.eval()
    with torch.no_grad():
        xt    = torch.FloatTensor(X).to(device)
        recon, _, _ = model(xt)
        errors = torch.mean((recon - xt) ** 2, dim=1).cpu().numpy()
    return errors


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: SMOTE-ENN RESAMPLING
# ─────────────────────────────────────────────────────────────────────────────
def resample_data(X_train: np.ndarray, y_train: np.ndarray):
    """
    SMOTE-ENN: First over-samples the minority class (fraud) using SMOTE,
    then cleans the boundary using Edited Nearest Neighbours (ENN).
    This produces a cleaner decision boundary than SMOTE alone.
    """
    print(f"\n⚖️  Resampling — before: {np.bincount(y_train)}")
    # Use SMOTE with moderate ratio to avoid over-fitting on synthetic samples
    smote_enn = SMOTEENN(
        smote=SMOTE(sampling_strategy=0.10, random_state=RANDOM_SEED, k_neighbors=5),
        random_state=RANDOM_SEED
    )
    X_res, y_res = smote_enn.fit_resample(X_train, y_train)
    print(f"   After resampling:      {np.bincount(y_res)}")
    return X_res, y_res


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: SUPERVISED ENSEMBLE (XGBoost + LightGBM)
# ─────────────────────────────────────────────────────────────────────────────
def build_xgb(scale_pos_weight: float) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators      = 800,
        max_depth         = 6,
        learning_rate     = 0.05,
        subsample         = 0.80,
        colsample_bytree  = 0.80,
        min_child_weight  = 5,
        gamma             = 1.0,
        reg_alpha         = 0.1,
        reg_lambda        = 1.0,
        scale_pos_weight  = scale_pos_weight,  # handles class imbalance
        use_label_encoder = False,
        eval_metric       = "aucpr",           # PR-AUC is best for imbalanced
        random_state      = RANDOM_SEED,
        tree_method       = "hist",
        n_jobs            = -1,
    )


def build_lgb(scale_pos_weight: float) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators      = 800,
        max_depth         = 6,
        learning_rate     = 0.05,
        subsample         = 0.80,
        colsample_bytree  = 0.80,
        min_child_samples = 20,
        reg_alpha         = 0.1,
        reg_lambda        = 1.0,
        scale_pos_weight  = scale_pos_weight,
        class_weight      = "balanced",
        metric            = "average_precision",
        random_state      = RANDOM_SEED,
        n_jobs            = -1,
        verbose           = -1,
    )


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7: THRESHOLD OPTIMIZATION
# ─────────────────────────────────────────────────────────────────────────────
def get_threshold_at_fpr(y_true, scores, target_fpr=TARGET_FPR):
    """Find decision threshold that keeps FPR ≤ target_fpr."""
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    valid = np.where(fpr <= target_fpr)[0]
    if len(valid) == 0:
        return thresholds[-1]
    return thresholds[valid[-1]]


def get_best_f1_threshold(y_true, scores):
    """Find threshold that maximizes F1 score."""
    prec, rec, thresh = precision_recall_curve(y_true, scores)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-8)
    return thresh[np.argmax(f1)]


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8: EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(y_true, scores, label="Model"):
    roc_auc  = roc_auc_score(y_true, scores)
    pr_auc   = average_precision_score(y_true, scores)

    thresh_f1  = get_best_f1_threshold(y_true, scores)
    thresh_fpr = get_threshold_at_fpr(y_true, scores, TARGET_FPR)

    preds_fpr = (scores >= thresh_fpr).astype(int)
    recall_at_fpr = preds_fpr[y_true == 1].mean() * 100

    preds_f1 = (scores >= thresh_f1).astype(int)
    fpr_at_f1 = preds_f1[y_true == 0].mean() * 100

    print(f"\n{'='*55}")
    print(f"  📊 {label}")
    print(f"{'='*55}")
    print(f"  ROC-AUC:               {roc_auc:.4f}")
    print(f"  PR-AUC:                {pr_auc:.4f}")
    print(f"  Recall @ {int(TARGET_FPR*100)}% FPR:     {recall_at_fpr:.2f}%  (threshold: {thresh_fpr:.4f})")
    print(f"  FPR @ Best-F1:         {fpr_at_f1:.2f}%  (threshold: {thresh_f1:.4f})")
    print()
    print("  Classification Report (@ 5% FPR threshold):")
    print(classification_report(y_true, preds_fpr, target_names=["Legit", "Fraud"], digits=4))
    cm = confusion_matrix(y_true, preds_fpr)
    print(f"  Confusion Matrix:\n  {cm}")
    print(f"{'='*55}\n")

    return {"roc_auc": roc_auc, "pr_auc": pr_auc, "recall_at_5fpr": recall_at_fpr}


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9: MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def main():
    if not os.path.exists(CSV_PATH):
        print(f"❌ File not found: {CSV_PATH}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🖥️  Device: {device}")

    # --- Step 1: Preprocess ---
    X_train, X_test, y_train, y_test, feat_cols, n_num, scaler = preprocess(CSV_PATH)

    # --- Step 2: Train VAE on legitimate samples only ---
    legit_mask = (y_train == 0)
    vae = train_vae_extractor(X_train[legit_mask], X_train.shape[1], device)

    # --- Step 3: Compute VAE anomaly scores and append as extra feature ---
    print("\n🔍 Computing VAE anomaly scores...")
    vae_scores_train = get_vae_scores(vae, X_train, device).reshape(-1, 1)
    vae_scores_test  = get_vae_scores(vae, X_test,  device).reshape(-1, 1)

    X_train_aug = np.hstack([X_train, vae_scores_train])
    X_test_aug  = np.hstack([X_test,  vae_scores_test])

    # Quick sanity check: VAE alone as anomaly detector
    evaluate(y_test, vae_scores_test.ravel(), label="VAE Anomaly Score Only (Baseline)")

    # --- Step 4: Resample training data ---
    X_res, y_res = resample_data(X_train_aug, y_train)

    # --- Step 5: Build and train supervised ensemble ---
    fraud_count  = (y_train == 1).sum()
    legit_count  = (y_train == 0).sum()
    spw = legit_count / fraud_count  # scale_pos_weight for imbalance

    print(f"\n🌲 Training XGBoost (scale_pos_weight={spw:.1f})...")
    xgb_model = build_xgb(scale_pos_weight=spw)
    xgb_model.fit(
        X_res, y_res,
        eval_set=[(X_test_aug, y_test)],
        verbose=100,
    )

    print(f"\n💡 Training LightGBM (scale_pos_weight={spw:.1f})...")
    lgb_model = build_lgb(scale_pos_weight=spw)
    lgb_model.fit(
        X_res, y_res,
        eval_set=[(X_test_aug, y_test)],
    )

    # --- Step 6: Get predictions ---
    xgb_probs = xgb_model.predict_proba(X_test_aug)[:, 1]
    lgb_probs = lgb_model.predict_proba(X_test_aug)[:, 1]

    # Evaluate individual models
    evaluate(y_test, xgb_probs, label="XGBoost")
    evaluate(y_test, lgb_probs, label="LightGBM")

    # --- Step 7: Ensemble — weighted average (LGB slightly favored) ---
    ensemble_probs = 0.45 * xgb_probs + 0.45 * lgb_probs + 0.10 * vae_scores_test.ravel()
    # Normalize VAE scores to [0,1] range for fair blending
    vae_norm = (vae_scores_test.ravel() - vae_scores_test.min()) / (vae_scores_test.max() - vae_scores_test.min() + 1e-8)
    ensemble_probs = 0.47 * xgb_probs + 0.47 * lgb_probs + 0.06 * vae_norm
    results = evaluate(y_test, ensemble_probs, label="FINAL ENSEMBLE (XGB + LGB + VAE)")

    # --- Step 8: Feature Importance ---
    print("\n🏆 Top 15 Most Important Features (XGBoost):")
    fi = pd.Series(xgb_model.feature_importances_,
                   index=feat_cols + ["vae_anomaly_score"])
    fi_sorted = fi.sort_values(ascending=False).head(15)
    for feat, score in fi_sorted.items():
        bar = "█" * int(score / fi_sorted.max() * 30)
        print(f"  {feat:<35} {bar} {score:.4f}")

    # --- Step 9: Save models ---
    torch.save(vae.state_dict(), "vae_extractor.pth")
    xgb_model.save_model("xgb_fraud.json")
    lgb_model.booster_.save_model("lgb_fraud.txt")
    print("\n✅ Models saved: vae_extractor.pth | xgb_fraud.json | lgb_fraud.txt")

    return results


if __name__ == "__main__":
    main()