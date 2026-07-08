#!/bin/bash
# Quick comparison of top-performing models
# Usage: bash scripts/compare_subset.sh

echo "=================================="
echo "Running Subset Comparison"
echo "=================================="

python run_batch.py \
    --dataset data/coco_editing/coco_editing_50.csv \
    --models masafusion instructp2p pnp nti imagic masactrl \
    --output_dir results_subset \
    --device cuda \
    --gpu_id 0 \
    --num_steps 50 \
    --guidance_scale 7.5 \
    --seed 42

echo ""
echo "=================================="
echo "Generating Visualizations"
echo "=================================="

python visualize_results.py \
    --results_dir results_subset \
    --output_dir visualizations_subset

echo ""
echo "=================================="
echo "Done! Check results in:"
echo "  - results_subset/"
echo "  - visualizations_subset/"
echo "=================================="
