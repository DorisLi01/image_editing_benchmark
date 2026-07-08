#!/bin/bash
# Run all models on specified dataset (CPU version)
# Usage: bash scripts/run_all_models.sh

echo "=================================="
echo "Running Full Model Comparison (CPU)"
echo "=================================="

python run_comprehensive_comparison.py \
    --dataset data/coco_editing/coco_editing_50.csv \
    --output_dir results_full_comparison \
    --device cpu \
    --num_steps 50 \
    --guidance_scale 7.5 \
    --seed 42 \
    --auto_discover

echo ""
echo "=================================="
echo "Generating Visualizations"
echo "=================================="

python visualize_results.py \
    --results_dir results_full_comparison \
    --output_dir visualizations_full

echo ""
echo "=================================="
echo "Done! Check results in:"
echo "  - results_full_comparison/"
echo "  - visualizations_full/"
echo "=================================="
