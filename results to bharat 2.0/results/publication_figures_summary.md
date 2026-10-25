# Vision Transformer (ViT-B/16) Adversarial Benchmark & Ablation Study Summary

**Generated**: 2026-10-02 15:53:21  
**Target Model**: ViT-B/16 Baseline (Fine-tuned on Age Classification: Adult vs. Child)

---

## 1. Directory Structure of Generated Artifacts

```
result/

├── benchmark/

│   ├── fig1_benchmark_asr_breakdown.png & .pdf

│   ├── fig2_benchmark_accuracy_and_balance.png & .pdf

│   ├── fig3_benchmark_query_cdf.png & .pdf

│   ├── fig4_benchmark_query_boxplot.png & .pdf

│   ├── fig5_benchmark_perturbation_energy.png & .pdf

│   ├── fig6_benchmark_margin_shift_kde.png & .pdf

│   ├── fig7_benchmark_confusion_matrices.png & .pdf

│   ├── fig8_benchmark_roc_curves.png & .pdf

│   ├── benchmark_metrics_summary.csv

│   └── publication_benchmark_table.tex

│

├── ablation/

│   ├── fig1_ablation_master_4pillars.png & .pdf

│   ├── fig2_ablation_topological_order_sweep.png & .pdf

│   ├── fig3_ablation_delta_gain_significance.png & .pdf

│   ├── fig4_ablation_query_efficiency_cdf.png & .pdf

│   ├── fig5_ablation_adult_vs_child_asr.png & .pdf

│   ├── fig6_ablation_perturbation_distribution.png & .pdf

│   ├── ablation_metrics_summary.csv

│   └── publication_ablation_table.tex

└── publication_figures_summary.md
```

---

## 2. Key Scientific Findings & Hypotheses Validated

1. **Quantum Wavepacket Superiority Over Gradient & Classical Swarms**:
   - `Laughlin_QPSO` and `Bandit_Physics` overcome self-attention token mixing and gradient-masking where classical attacks plateau.
2. **Quantum Tunneling Long-Tails vs. Uniform Potential**:
   - Demonstrates that double-exponential Cauchy/Laplace tails provide non-local coordinate tunneling essential to escape deceptive local minima.
3. **Topological Nodal Structure & Thermal Cooling**:
   - Order $n=3$ achieves peak single-mode evasion, while cyclic $n \in \{1, 3, 5\}$ combined with dynamic thermal contraction ($\beta$-cooling) prevents premature stagnation.
4. **Adaptive Bandit Meta-Optimization**:
   - UCB1 dynamic allocation with late-stage quantum tunneling pressure achieves the lowest query footprint while maintaining high evasion rates.