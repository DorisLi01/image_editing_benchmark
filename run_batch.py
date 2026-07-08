"""
Batch evaluation script for running multiple models on a dataset
Usage:
    python run_batch.py --dataset data/pie_bench.csv --models masafusion sde_diffedit nti --output_dir results
"""
import argparse
import os
import json
import pandas as pd
from pathlib import Path
from PIL import Image
import torch
from tqdm import tqdm
import time

from main import get_model, evaluate_edit


def run_batch_evaluation(
    dataset_path: str,
    models: list,
    output_dir: str = 'results',
    device: str = 'cuda',
    gpu_id: int = 0,
    num_steps: int = 50,
    guidance_scale: float = 7.5,
    seed: int = 42
):
    """
    Run batch evaluation on a dataset with multiple models.

    Args:
        dataset_path: Path to CSV file with columns: image_path, source_prompt, target_prompt
        models: List of model names to evaluate
        output_dir: Directory to save results
        device: Device to run on
        gpu_id: GPU ID to use
        num_steps: Number of diffusion steps
        guidance_scale: Guidance scale
        seed: Random seed
    """
    # Set GPU
    if device == 'cuda':
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
        device = 'cuda:0'

    # Load dataset
    print(f"Loading dataset: {dataset_path}")
    df = pd.read_csv(dataset_path)
    print(f"Found {len(df)} test cases")

    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Results storage
    all_results = []

    # Iterate over models
    for model_name in models:
        print(f"\n{'='*80}")
        print(f"Evaluating model: {model_name}")
        print(f"{'='*80}\n")

        model_output_dir = output_dir / model_name
        model_output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize model
        print(f"Loading {model_name}...")
        try:
            model = get_model(
                model_name,
                device=device,
                num_steps=num_steps,
                guidance_scale=guidance_scale
            )
        except Exception as e:
            print(f"Error loading {model_name}: {e}")
            continue

        model_results = []

        # Process each image
        for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"{model_name}"):
            try:
                # Load image
                image_path = row['image_path']
                source_prompt = row['source_prompt']
                target_prompt = row['target_prompt']

                if not os.path.exists(image_path):
                    print(f"Warning: Image not found: {image_path}")
                    continue

                source_img = Image.open(image_path).convert('RGB')

                # Edit image
                start_time = time.time()
                edited_img = model.edit_image(
                    source_img,
                    source_prompt,
                    target_prompt,
                    seed=seed
                )
                inference_time = time.time() - start_time

                # Save edited image
                image_name = Path(image_path).stem
                output_path = model_output_dir / f"{image_name}_edited.png"
                edited_img.save(output_path)

                # Ensure both images have the same size for evaluation
                if edited_img.size != source_img.size:
                    edited_img = edited_img.resize(source_img.size, Image.LANCZOS)

                # Evaluate
                metrics = evaluate_edit(
                    source_img,
                    edited_img,
                    source_prompt,
                    target_prompt,
                    device=device
                )

                # Store results
                result = {
                    'model': model_name,
                    'image_id': idx,
                    'image_path': image_path,
                    'source_prompt': source_prompt,
                    'target_prompt': target_prompt,
                    'output_path': str(output_path),
                    'inference_time': inference_time,
                    **metrics
                }
                model_results.append(result)

            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                continue

        # Cleanup model
        model.cleanup()

        # Save model results
        model_results_path = model_output_dir / 'results.json'
        with open(model_results_path, 'w') as f:
            json.dump(model_results, f, indent=2)

        # Compute aggregate statistics
        if model_results:
            df_results = pd.DataFrame(model_results)
            aggregate_stats = {
                'model': model_name,
                'num_images': len(model_results),
                'lpips_mean': df_results['lpips'].mean(),
                'lpips_std': df_results['lpips'].std(),
                'ssim_mean': df_results['ssim'].mean(),
                'ssim_std': df_results['ssim'].std(),
                'clip_directional_sim_mean': df_results['clip_directional_sim'].mean(),
                'clip_directional_sim_std': df_results['clip_directional_sim'].std(),
                'inference_time_mean': df_results['inference_time'].mean(),
                'inference_time_std': df_results['inference_time'].std(),
            }

            if 'image_reward' in df_results.columns and df_results['image_reward'].notna().any():
                aggregate_stats['image_reward_mean'] = df_results['image_reward'].mean()
                aggregate_stats['image_reward_std'] = df_results['image_reward'].std()

            # Save aggregate stats
            stats_path = model_output_dir / 'aggregate_stats.json'
            with open(stats_path, 'w') as f:
                json.dump(aggregate_stats, f, indent=2)

            print(f"\n{model_name} Results:")
            print(f"  LPIPS: {aggregate_stats['lpips_mean']:.4f} ± {aggregate_stats['lpips_std']:.4f}")
            print(f"  SSIM: {aggregate_stats['ssim_mean']:.4f} ± {aggregate_stats['ssim_std']:.4f}")
            print(f"  CLIP Dir Sim: {aggregate_stats['clip_directional_sim_mean']:.4f} ± {aggregate_stats['clip_directional_sim_std']:.4f}")
            print(f"  Inference Time: {aggregate_stats['inference_time_mean']:.2f}s ± {aggregate_stats['inference_time_std']:.2f}s")

            all_results.append(aggregate_stats)

    # Save comparison results
    if all_results:
        comparison_df = pd.DataFrame(all_results)
        comparison_path = output_dir / 'comparison.csv'
        comparison_df.to_csv(comparison_path, index=False)
        print(f"\n{'='*80}")
        print(f"Saved comparison results to: {comparison_path}")
        print(f"{'='*80}\n")
        print(comparison_df.to_string())


def main():
    parser = argparse.ArgumentParser(description='Batch Image Editing Evaluation')
    parser.add_argument('--dataset', type=str, required=True,
                        help='Path to dataset CSV file')
    parser.add_argument('--models', nargs='+', required=True,
                        help='List of models to evaluate')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Directory to save results')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to run on (cuda/cpu)')
    parser.add_argument('--gpu_id', type=int, default=0,
                        help='GPU ID to use')
    parser.add_argument('--num_steps', type=int, default=50,
                        help='Number of diffusion steps')
    parser.add_argument('--guidance_scale', type=float, default=7.5,
                        help='Guidance scale')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')

    args = parser.parse_args()

    run_batch_evaluation(
        dataset_path=args.dataset,
        models=args.models,
        output_dir=args.output_dir,
        device=args.device,
        gpu_id=args.gpu_id,
        num_steps=args.num_steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed
    )


if __name__ == '__main__':
    main()
