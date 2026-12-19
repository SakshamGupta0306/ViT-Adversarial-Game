#!/usr/bin/env bash
# ==============================================================================
# run_ablation_20k.sh
# ==============================================================================
# Master Execution Script for Full 20,000-Image ViT Swarm & Physics Ablation Suite
# Evaluates 14 Systematic Variants across 4 Theoretical Pillars in Native FP16.
#
# Hardware Targets: NVIDIA L40S 48GB GPU / CUDA 12.x
# Output Deliverables:
#   - Checkpoint : ablation_checkpoint_20k.json
#   - CSV        : ablation_results_20k.csv
#   - LaTeX      : ablation_latex_table_20k.tex
#   - Markdown   : ablation_summary_20k.md
#   - Log        : ablation_suite_20k.log
# ==============================================================================

set -e

PROJECT_DIR="/home/saksham/projects/age-guesser"
cd "${PROJECT_DIR}"

# 1. Activate Python Environment
if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
    echo "✅ Activated virtual environment: $(which python)"
else
    echo "⚠️ venv/bin/activate not found. Using system python: $(which python)"
fi

# 2. CUDA Memory Allocation Environment
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:256,garbage_collection_threshold:0.8"
export PYTHONUNBUFFERED=1

# 3. Preserve 1,000 Pilot Progress (Optional Warm Start)
# If 1k checkpoint exists and 20k checkpoint does not, copy it over so completed 1k images are skipped!
if [ -f "ablation_checkpoint.json" ] && [ ! -f "ablation_checkpoint_20k.json" ]; then
    echo "📦 Detected 1,000-image pilot checkpoint ('ablation_checkpoint.json')."
    echo "   Copying to 'ablation_checkpoint_20k.json' to avoid recomputing completed images..."
    cp ablation_checkpoint.json ablation_checkpoint_20k.json
    echo "   ✅ 1,000 images per variant will be smoothly preserved and skipped!"
fi

echo "==============================================================================="
echo "🚀 LAUNCHING 20,000-IMAGE ViT SWARM & PHYSICS ABLATION BENCHMARK"
echo "==============================================================================="
echo "Dataset Samples  : 20,000 (10,000 adult / 10,000 child from ./CDAC_sampled_20k)"
echo "Batch Size       : 48 (Active-mask early exit enabled)"
echo "Particles (N)    : 40"
echo "Iterations (T)   : 150"
echo "Epsilon (eps)    : 0.08"
echo "Variants         : All 14 Theoretical Taxonomy Models"
echo "Log File         : ablation_suite_20k.log"
echo "Checkpoint       : ablation_checkpoint_20k.json"
echo "Results CSV      : ablation_results_20k.csv"
echo "LaTeX Table      : ablation_latex_table_20k.tex"
echo "Markdown Summary : ablation_summary_20k.md"
echo "==============================================================================="

nohup python vit_adversarial_suite/run_vit_ablation_suite.py \
    --samples 20000 \
    --batch-size 48 \
    --iterations 150 \
    --particles 40 \
    --epsilon 0.08 \
    --baseline Vanilla_QPSO \
    --checkpoint-file ablation_checkpoint_20k.json \
    --results-csv ablation_results_20k.csv \
    --latex-file ablation_latex_table_20k.tex \
    --markdown-file ablation_summary_20k.md \
    > ablation_suite_20k.log 2>&1 &

PID=$!
echo "✅ Ablation suite successfully launched in background with PID: ${PID}"
echo ""
echo "To monitor live execution progress, run:"
echo "    tail -f ablation_suite_20k.log"
echo ""
echo "To check background process status:"
echo "    ps aux | grep run_vit_ablation_suite.py"
echo "==============================================================================="
