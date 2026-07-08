"""
Comprehensive batch evaluation script with enhanced features:
- Auto-discovery of all available models
- Checkpoint saving and resume capability
- Better error handling and logging
- Progress tracking with ETA
- Automatic visualization generation

Usage:
    python run_comprehensive_comparison.py --dataset data/coco_editing/coco_editing_50.csv --output_dir results_full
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
import traceback
from datetime import datetime

from main import get_model, evaluate_edit


def discover_models():
    """
    Auto-discover all available models from models/ directory.

    Returns:
        List of model names
    """
    models_dir = Path(__file__).parent / 'models'
    model_files = models_dir.glob('*.py')

    # Exclude base_model and __init__
    exclude = {'base_model.py', '__init__.py', 'masafusion_simple.py'}

    models = []
    for f in model_files:
        if f.name not in exclude:
            # Convert filename to model name (e.g., masafusion.py -> masafusion)
            model_name = f.stem
            models.append(model_name)

    return sorted(models)


def load_checkpoint(checkpoint_path):
    """Load checkpoint if exists."""
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, 'r') as f:
            return json.load(f)
    return None


def save_checkpoint(checkpoint_path, data):
    """Save checkpoint."""
    with open(checkpoint_path, 'w') as f:
        json.dump(data, f, indent=2)


def run_comprehensive_evaluation(
    dataset_path: str,
    models: list = None,
    output_dir: str = 'results_comprehensive',
    device: str = 'cuda',
    gpu_id: int = 0,
    num_steps: int = 50,
    guidance_scale: float = 7.5,
    seed: int = 42,
    resume: bool = True,
    auto_discover: bool = False
):
    """
    Run comprehensive evaluation on multiple models.

    Args:
        dataset_path: Path to CSV file with columns: image_path, source_prompt, target_prompt
        models: List of model names (None = use all discovered models)
        output_dir: Directory to save results
        device: Device to run on
        gpu_id: GPU ID
        num_steps: Diffusion steps
        guidance_scale: Guidance scale
        seed: Random seed
        resume: Resume from checkpoint if available
        auto_discover: Automatically discover all models
    """
    # Set GPU
    if device == 'cuda':
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
        device = 'cuda:0'

    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Setup logging
    log_file = output_dir / f'experiment_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'

    def log(message):
        """Log message to both console and file."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_message = f"[{timestamp}] {message}"
        print(log_message)
        with open(log_file, 'a') as f:
            f.write(log_message + '\n')

    log("="*80)
    log("COMPREHENSIVE IMAGE EDITING BENCHMARK")
    log("="*80)

    # Load dataset
    log(f"Loading dataset: {dataset_path}")
    df = pd.read_csv(dataset_path)
    log(f"Found {len(df)} test cases")

    # Determine models to evaluate
    if auto_discover or models is None:
        models = discover_models()
        log(f"Auto-discovered {len(models)} models: {', '.join(models)}")
    else:
        log(f"Evaluating {len(models)} specified models: {', '.join(models)}")

    # Load checkpoint
    checkpoint_path = output_dir / 'checkpoint.json'
    checkpoint = load_checkpoint(checkpoint_path) if resume else None
    completed_models = checkpoint['completed_models'] if checkpoint else []

    if completed_models:
        log(f"Resuming: {len(completed_models)} models already completed")
        models = [m for m in models if m not in completed_models]

    # Results storage
    all_results = []

    # Evaluate each model
    for model_idx, model_name in enumerate(models):
        log("\n" + "="*80)
        log(f"Model {model_idx+1}/{len(models)}: {model_name}")
        log("="*80)

        model_output_dir = output_dir / model_name
        model_output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize model
        log(f"Loading {model_name}...")
        model_start_time = time.time()

        try:
            model = get_model(
                model_name,
                device=device,
                num_steps=num_steps,
                guidance_scale=guidance_scale
            )
        except Exception as e:
            log(f"ERROR: Failed to load {model_name}: {e}")
            log(traceback.format_exc())

            # Save error log
            error_log = model_output_dir / 'error.log'
            with open(error_log, 'w') as f:
                f.write(f"Failed to load model\n")
                f.write(f"Error: {e}\n")
                f.write(traceback.format_exc())

            continue

        model_results = []
        errors = []

        # Process each image
        for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"{model_name}", ncols=100):
            try:
                image_path = row['image_path']
                source_prompt = row['source_prompt']
                target_prompt = row['target_prompt']

                if not os.path.exists(image_path):
                    log(f"Warning: Image not found: {image_path}")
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

                # Resize if needed for evaluation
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

                # Save checkpoint after each image
                checkpoint_data = {
                    'completed_models': completed_models,
                    'current_model': model_name,
                    'processed_images': len(model_results)
                }
                save_checkpoint(checkpoint_path, checkpoint_data)

            except Exception as e:
                error_msg = f"Error processing {image_path}: {e}"
                log(error_msg)
                errors.append({
                    'image_path': image_path,
                    'error': str(e),
                    'traceback': traceback.format_exc()
                })

        # Cleanup model
        model.cleanup()
        torch.cuda.empty_cache()

        model_elapsed = time.time() - model_start_time

        # Save model results
        if model_results:
            model_results_path = model_output_dir / 'results.json'
            with open(model_results_path, 'w') as f:
                json.dump(model_results, f, indent=2)

            # Compute aggregate statistics
            df_results = pd.DataFrame(model_results)
            aggregate_stats = {
                'model': model_name,
                'num_images': len(model_results),
                'num_errors': len(errors),
                'lpips_mean': float(df_results['lpips'].mean()),
                'lpips_std': float(df_results['lpips'].std()),
                'ssim_mean': float(df_results['ssim'].mean()),
                'ssim_std': float(df_results['ssim'].std()),
                'clip_directional_sim_mean': float(df_results['clip_directional_sim'].mean()),
                'clip_directional_sim_std': float(df_results['clip_directional_sim'].std()),
                'inference_time_mean': float(df_results['inference_time'].mean()),
                'inference_time_std': float(df_results['inference_time'].std()),
                'total_time': model_elapsed
            }

            if 'image_reward' in df_results.columns and df_results['image_reward'].notna().any():
                aggregate_stats['image_reward_mean'] = float(df_results['image_reward'].mean())
                aggregate_stats['image_reward_std'] = float(df_results['image_reward'].std())

            # Save aggregate stats
            stats_path = model_output_dir / 'aggregate_stats.json'
            with open(stats_path, 'w') as f:
                json.dump(aggregate_stats, f, indent=2)

            # Log results
            log(f"\n{model_name} Results:")
            log(f"  Processed: {len(model_results)}/{len(df)} images")
            log(f"  Errors: {len(errors)}")
            log(f"  LPIPS: {aggregate_stats['lpips_mean']:.4f} ± {aggregate_stats['lpips_std']:.4f}")
            log(f"  SSIM: {aggregate_stats['ssim_mean']:.4f} ± {aggregate_stats['ssim_std']:.4f}")
            log(f"  CLIP Dir Sim: {aggregate_stats['clip_directional_sim_mean']:.4f} ± {aggregate_stats['clip_directional_sim_std']:.4f}")
            log(f"  Inference Time: {aggregate_stats['inference_time_mean']:.2f}s ± {aggregate_stats['inference_time_std']:.2f}s")
            log(f"  Total Time: {model_elapsed:.2f}s")

            all_results.append(aggregate_stats)

        # Save errors if any
        if errors:
            errors_path = model_output_dir / 'errors.json'
            with open(errors_path, 'w') as f:
                json.dump(errors, f, indent=2)

        # Update checkpoint
        completed_models.append(model_name)
        checkpoint_data = {
            'completed_models': completed_models,
            'current_model': None,
            'processed_images': 0
        }
        save_checkpoint(checkpoint_path, checkpoint_data)

    # Save comparison results
    if all_results:
        log("\n" + "="*80)
        log("FINAL COMPARISON")
        log("="*80)

        comparison_df = pd.DataFrame(all_results)
        comparison_path = output_dir / 'comparison.csv'
        comparison_df.to_csv(comparison_path, index=False)

        log(f"\nSaved comparison results to: {comparison_path}")
        log("\nComparison Table:")
        log(comparison_df.to_string())

        # Generate ranking
        log("\n" + "="*80)
        log("MODEL RANKING")
        log("="*80)

        # Normalize metrics for ranking (0-1 scale)
        ranking_df = comparison_df.copy()

        # Lower is better: LPIPS, inference_time
        ranking_df['lpips_score'] = 1 - (ranking_df['lpips_mean'] / ranking_df['lpips_mean'].max())
        ranking_df['time_score'] = 1 - (ranking_df['inference_time_mean'] / ranking_df['inference_time_mean'].max())

        # Higher is better: SSIM, CLIP
        ranking_df['ssim_score'] = ranking_df['ssim_mean'] / ranking_df['ssim_mean'].max()
        ranking_df['clip_score'] = ranking_df['clip_directional_sim_mean'] / ranking_df['clip_directional_sim_mean'].max()

        # Overall score (weighted average)
        ranking_df['overall_score'] = (
            0.3 * ranking_df['lpips_score'] +
            0.3 * ranking_df['ssim_score'] +
            0.3 * ranking_df['clip_score'] +
            0.1 * ranking_df['time_score']
        )

        ranking_df = ranking_df.sort_values('overall_score', ascending=False)

        ranking_path = output_dir / 'ranking.csv'
        ranking_df[['model', 'overall_score', 'lpips_score', 'ssim_score', 'clip_score', 'time_score']].to_csv(ranking_path, index=False)

        for rank, row in enumerate(ranking_df.itertuples(), 1):
            log(f"{rank}. {row.model}: {row.overall_score:.4f}")

        log(f"\nSaved ranking to: {ranking_path}")

    # Clean up checkpoint
    if checkpoint_path.exists():
        checkpoint_path.unlink()

    log("\n" + "="*80)
    log("EVALUATION COMPLETE!")
    log("="*80)
    log(f"Results saved to: {output_dir}")
    log(f"Log saved to: {log_file}")


def main():
    parser = argparse.ArgumentParser(description='Comprehensive Image Editing Benchmark')
    parser.add_argument('--dataset', type=str, required=True,
                        help='Path to dataset CSV file')
    parser.add_argument('--models', nargs='*', default=None,
                        help='List of models to evaluate (default: auto-discover all)')
    parser.add_argument('--output_dir', type=str, default='results_comprehensive',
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
    parser.add_argument('--no_resume', action='store_true',
                        help='Do not resume from checkpoint')
    parser.add_argument('--auto_discover', action='store_true',
                        help='Auto-discover all available models')

    args = parser.parse_args()

    run_comprehensive_evaluation(
        dataset_path=args.dataset,
        models=args.models,
        output_dir=args.output_dir,
        device=args.device,
        gpu_id=args.gpu_id,
        num_steps=args.num_steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        resume=not args.no_resume,
        auto_discover=args.auto_discover or args.models is None
    )


if __name__ == '__main__':
    main()
