"""
generate_benchmark_plots.py
===========================
Generates publication-ready figures (300 DPI) from:
  - benchmark_results.csv (Summary statistics)
  - benchmark_checkpoint_complete.json (Sample-level granular data)

Usage:
  python generate_benchmark_plots.py
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set publication style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
    'figure.dpi': 300
})

CHECKPOINT_FILE = "benchmark_checkpoint_complete.json"
RESULTS_FILE = "benchmark_results.csv"
OUTPUT_DIR = "./benchmark_figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_asr_and_accuracy_comparison(df):
    """Figure 1: Overall, Adult, Child ASR and Balanced Accuracy comparison."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    engines = df["Engine"]
    x = np.arange(len(engines))
    width = 0.25
    
    # Left: ASR Breakdown
    ax1.bar(x - width, df["Overall_ASR_%"].astype(float), width, label="Overall ASR", color="#2b5c8f")
    ax1.bar(x, df["Adult_ASR_%"].astype(float), width, label="Adult ASR", color="#e26d5c")
    ax1.bar(x + width, df["Child_ASR_%"].astype(float), width, label="Child ASR", color="#38b000")
    
    ax1.set_ylabel("Attack Success Rate (%)")
    ax1.set_title("Attack Success Rate (ASR) by Class")
    ax1.set_xticks(x)
    ax1.set_xticklabels(engines, rotation=40, ha="right")
    ax1.set_ylim(0, 105)
    ax1.legend(loc="upper left")
    
    # Right: Accuracy Retention
    ax2.bar(x - width/2, df["Adv_Acc_%"].astype(float), width, label="Adversarial Acc", color="#6c757d")
    ax2.bar(x + width/2, df["Balanced_Adv_Acc_%"].astype(float), width, label="Balanced Adv Acc", color="#7209b7")
    
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Post-Attack Accuracy & Balanced Accuracy")
    ax2.set_xticks(x)
    ax2.set_xticklabels(engines, rotation=40, ha="right")
    ax2.set_ylim(0, 105)
    ax2.legend(loc="upper right")
    
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "fig1_asr_and_accuracy_comparison.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {save_path}")


def plot_query_efficiency_cdf(data):
    """Figure 2: Query count Cumulative Distribution Function (CDF)."""
    plt.figure(figsize=(8, 5))
    
    colors = sns.color_palette("tab10", len(data.keys()))
    
    for (engine_name, records), color in zip(data.items(), colors):
        queries = [r["queries_used"] for r in records.values() if r.get("is_fooled", False)]
        if len(queries) == 0:
            continue
        sorted_q = np.sort(queries)
        cdf = np.arange(1, len(sorted_q) + 1) / len(sorted_q)
        plt.plot(sorted_q, cdf, label=engine_name, linewidth=2, color=color)
        
    plt.xlabel("Forward Pass Query Count")
    plt.ylabel("Cumulative Proportion of Successful Evasions")
    plt.title("Query Efficiency: Evasion Convergence CDF")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.grid(True, linestyle="--", alpha=0.6)
    
    save_path = os.path.join(OUTPUT_DIR, "fig2_query_efficiency_cdf.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {save_path}")


def plot_perturbation_distributions(data):
    """Figure 3: L_inf and L2 perturbation distribution boxplots."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    linf_records, l2_records = [], []
    for engine_name, records in data.items():
        for r in records.values():
            linf_records.append({"Engine": engine_name, "L_inf": r["l_inf_norm"]})
            l2_records.append({"Engine": engine_name, "L2": r["l2_norm"]})
            
    df_linf = pd.DataFrame(linf_records)
    df_l2 = pd.DataFrame(l2_records)
    
    if not df_linf.empty and not df_l2.empty:
        sns.boxplot(data=df_linf, x="Engine", y="L_inf", ax=ax1, palette="Blues_r")
        ax1.set_title("Perturbation Magnitude ($L_\\infty$ Norm)")
        ax1.set_xticklabels(ax1.get_xticklabels(), rotation=40, ha="right")
        ax1.set_ylabel("$L_\\infty$ Max Delta")
        
        sns.boxplot(data=df_l2, x="Engine", y="L2", ax=ax2, palette="Oranges_r")
        ax2.set_title("Perturbation Energy ($L_2$ Norm)")
        ax2.set_xticklabels(ax2.get_xticklabels(), rotation=40, ha="right")
        ax2.set_ylabel("$L_2$ Total Energy")
        
        plt.tight_layout()
        save_path = os.path.join(OUTPUT_DIR, "fig3_perturbation_distributions.png")
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
        print(f"  ✅ Saved: {save_path}")


def plot_confusion_matrices(data):
    """Figure 4: 2x2 Confusion Matrices for all engines."""
    n_engines = len(data)
    if n_engines == 0: return
    
    cols = 4
    rows = (n_engines + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    axes = np.array(axes).reshape(-1)
    
    for idx, (engine_name, records) in enumerate(data.items()):
        ax = axes[idx]
        y_true = [r["true_label"] for r in records.values()]
        y_adv = [r["adv_pred"] for r in records.values()]
        
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_true, y_adv, labels=[0, 1])
        
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Adult", "Child"], yticklabels=["Adult", "Child"])
        ax.set_title(engine_name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        
    for j in range(idx + 1, len(axes)):
        fig.delaxes(axes[j])
        
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "fig4_confusion_matrices.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {save_path}")


def plot_margin_shift_distribution(data):
    """Figure 5: Logit Margin Shift (Margin = logit_wrong - logit_true)."""
    plt.figure(figsize=(9, 5))
    
    for engine_name, records in data.items():
        margins = []
        for r in records.values():
            logits = np.array(r["adv_logits"])
            true_idx = r["true_label"]
            wrong_idx = 1 - true_idx
            margin = logits[wrong_idx] - logits[true_idx]
            margins.append(margin)
            
        if len(margins) > 0:
            sns.kdeplot(margins, label=engine_name, fill=True, alpha=0.15, linewidth=1.8)
            
    plt.axvline(0, color="red", linestyle="--", linewidth=1.5, label="Evasion Threshold (Margin > 0)")
    plt.xlabel("Adversarial Margin ($f_{wrong} - f_{true}$)")
    plt.ylabel("Density")
    plt.title("Adversarial Margin Distribution Post-Attack")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.grid(True, linestyle="--", alpha=0.5)
    
    save_path = os.path.join(OUTPUT_DIR, "fig5_margin_shift_distribution.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {save_path}")


def plot_ablation_study(df_ablation):
    """Figure 6: Swarm Component Ablation Study (ASR & Query Efficiency)."""
    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    
    variants = df_ablation["Engine"] if "Engine" in df_ablation.columns else df_ablation["Variant"]
    x = np.arange(len(variants))
    
    # Left Axis: ASR (%)
    color_asr = "#1d3557"
    ax1.set_xlabel("Swarm Component Ablation Variant", fontweight="bold", labelpad=10)
    ax1.set_ylabel("Attack Success Rate (%)", color=color_asr, fontweight="bold")
    bars = ax1.bar(x, df_ablation["Overall_ASR_%"].astype(float), color="#457b9d", alpha=0.85, width=0.45, label="Overall ASR (%)")
    ax1.tick_params(axis='y', labelcolor=color_asr)
    ax1.set_ylim(0, 110)
    ax1.set_xticks(x)
    ax1.set_xticklabels(variants, rotation=30, ha="right", fontsize=9.5)
    
    # Value annotations on bars
    for bar in bars:
        height = bar.get_height()
        ax1.annotate(f'{height:.1f}%',
                     xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 3),  # 3 points vertical offset
                     textcoords="offset points",
                     ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Right Axis: Mean Query Count (if available)
    if "Avg_Queries" in df_ablation.columns:
        ax2 = ax1.twinx()
        color_queries = "#e63946"
        ax2.set_ylabel("Mean Forward Pass Queries", color=color_queries, fontweight="bold")
        queries = df_ablation["Avg_Queries"].astype(float)
        line = ax2.plot(x, queries, color=color_queries, marker='o', linewidth=2.5, markersize=8, label="Mean Queries")
        ax2.tick_params(axis='y', labelcolor=color_queries)
        ax2.grid(False)
        
        # Combined legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    else:
        ax1.legend(loc="upper left")
        
    plt.title("Swarm Component Ablation Study: Evasion Power vs. Query Cost", fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "fig6_swarm_component_ablation.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {save_path}")


def main():
    print("\n" + "="*70)
    print("📊 GENERATING PUBLICATION BENCHMARK FIGURES")
    print("="*70)
    
    # 1. Load CSV Summary
    if os.path.exists(RESULTS_FILE):
        df_results = pd.read_csv(RESULTS_FILE)
        print(f"📂 Loaded results summary: {RESULTS_FILE}")
        plot_asr_and_accuracy_comparison(df_results)
    else:
        print(f"⚠️ {RESULTS_FILE} not found. Skipping aggregate comparison bar chart.")

    # 2. Load Ablation Results (if present)
    ablation_file = "ablation_results.csv"
    if os.path.exists(ablation_file):
        df_ablation = pd.read_csv(ablation_file)
        print(f"📂 Loaded ablation results: {ablation_file}")
        plot_ablation_study(df_ablation)

    # 3. Load Granular Checkpoint
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, 'r') as f:
            checkpoint_data = json.load(f)
        print(f"📂 Loaded granular sample records: {CHECKPOINT_FILE}")
        
        plot_query_efficiency_cdf(checkpoint_data)
        plot_perturbation_distributions(checkpoint_data)
        plot_confusion_matrices(checkpoint_data)
        plot_margin_shift_distribution(checkpoint_data)
    else:
        print(f"⚠️ {CHECKPOINT_FILE} not found. Run run_vit_benchmark.py first.")

    print("\n" + "="*70)
    print(f"✅ All figures saved to directory: {OUTPUT_DIR}/")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
