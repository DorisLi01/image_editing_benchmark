"""
Main entry point for image editing benchmark
Usage:
    python main.py --model masafusion --image data/test.png --source_prompt "a cat" --target_prompt "a dog"
    python main.py --model sde_diffedit --image data/test.png --source_prompt "a cat" --target_prompt "a dog"
"""
import argparse
import os
import time
import json
from pathlib import Path
from PIL import Image
import torch

# Import models
from models.base_model import BaseEditingModel

# Import metrics
from metrics import (
    LPIPSMetric,
    CLIPDirectionalSimilarity,
    SSIMMetric,
    ImageRewardMetric
)


def get_model(model_name: str, device: str, **kwargs) -> BaseEditingModel:
    """
    Factory function to get the appropriate model.

    Args:
        model_name: Name of the model to use
        device: Device to run on
        **kwargs: Additional model parameters

    Returns:
        Instantiated model
    """
    model_name_lower = model_name.lower().replace('-', '_').replace(' ', '_')

    # Import and instantiate the appropriate model
    if model_name_lower == 'masafusion':
        from models.masafusion import MasaFusionModel
        return MasaFusionModel(device=device, **kwargs)
    elif model_name_lower == 'masactrl':
        from models.masactrl import MasaCtrlModel
        return MasaCtrlModel(device=device, **kwargs)
    elif model_name_lower == 'sde_diffedit':
        from models.sde_diffedit import SDEDiffEditModel
        return SDEDiffEditModel(device=device, **kwargs)
    elif model_name_lower == 'nti':
        from models.nti import NTIModel
        return NTIModel(device=device, **kwargs)
    elif model_name_lower == 'pnp':
        from models.pnp import PnPModel
        return PnPModel(device=device, **kwargs)
    elif model_name_lower == 'instructp2p':
        from models.instructp2p import InstructP2PModel
        return InstructP2PModel(device=device, **kwargs)
    elif model_name_lower == 'diffedit':
        from models.diffedit import DiffEditModel
        return DiffEditModel(device=device, **kwargs)
    elif model_name_lower == 'imagic':
        from models.imagic import ImagicModel
        return ImagicModel(device=device, **kwargs)
    elif model_name_lower == 'tokenflow':
        from models.tokenflow import TokenFlowModel
        return TokenFlowModel(device=device, **kwargs)
    elif model_name_lower == 'negative_prompt_inversion' or model_name_lower == 'npi':
        from models.negative_prompt_inversion import NegativePromptInversionModel
        return NegativePromptInversionModel(device=device, **kwargs)
    elif model_name_lower == 'edict':
        from models.edict import EDICTModel
        return EDICTModel(device=device, **kwargs)
    elif model_name_lower == 'nive':
        from models.nive import NIVEModel
        return NIVEModel(device=device, **kwargs)
    elif model_name_lower == 'glide':
        from models.glide import GLIDEModel
        return GLIDEModel(device=device, **kwargs)
    elif model_name_lower == 'blended_diffusion' or model_name_lower == 'blendeddiffusion':
        from models.blended_diffusion import BlendedDiffusionModel
        return BlendedDiffusionModel(device=device, **kwargs)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def evaluate_edit(
    source_img: Image.Image,
    edited_img: Image.Image,
    source_prompt: str,
    target_prompt: str,
    device: str = 'cuda'
) -> dict:
    """
    Evaluate the quality of an image edit using multiple metrics.

    Args:
        source_img: Original image
        edited_img: Edited image
        source_prompt: Source text prompt
        target_prompt: Target text prompt
        device: Device to run metrics on

    Returns:
        Dictionary of metric scores
    """
    results = {}

    # LPIPS - perceptual similarity (lower is better for background preservation)
    print("Computing LPIPS...")
    lpips_metric = LPIPSMetric(device=device)
    results['lpips'] = lpips_metric.compute(source_img, edited_img)

    # SSIM - structural similarity (higher is better for background preservation)
    print("Computing SSIM...")
    ssim_metric = SSIMMetric()
    results['ssim'] = ssim_metric.compute(source_img, edited_img)

    # CLIP Directional Similarity (higher is better)
    print("Computing CLIP Directional Similarity...")
    clip_metric = CLIPDirectionalSimilarity(device=device)
    results['clip_directional_sim'] = clip_metric.compute(
        source_img, edited_img, source_prompt, target_prompt
    )

    # ImageReward (higher is better)
    print("Computing ImageReward...")
    try:
        reward_metric = ImageRewardMetric(device=device)
        results['image_reward'] = reward_metric.compute(edited_img, target_prompt)
    except Exception as e:
        print(f"Warning: ImageReward computation failed: {e}")
        results['image_reward'] = None

    return results


def main():
    parser = argparse.ArgumentParser(description='Image Editing Benchmark')
    parser.add_argument('--model', type=str, required=True,
                        help='Model to use (e.g., masafusion, sde_diffedit, nti, pnp)')
    parser.add_argument('--image', type=str, required=True,
                        help='Path to input image')
    parser.add_argument('--source_prompt', type=str, required=True,
                        help='Source prompt describing the original image')
    parser.add_argument('--target_prompt', type=str, required=True,
                        help='Target prompt describing the desired edit')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Directory to save results')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to run on (cuda/cpu)')
    parser.add_argument('--gpu_id', type=int, default=0,
                        help='GPU ID to use')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--skip_metrics', action='store_true',
                        help='Skip metric computation')

    # Model-specific parameters
    parser.add_argument('--num_steps', type=int, default=50,
                        help='Number of diffusion steps')
    parser.add_argument('--guidance_scale', type=float, default=7.5,
                        help='Guidance scale')

    args = parser.parse_args()

    # Set GPU
    if args.device == 'cuda':
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
        device = 'cuda:0'
    else:
        device = 'cpu'

    # Set seed
    torch.manual_seed(args.seed)

    # Load image
    print(f"Loading image: {args.image}")
    source_img = Image.open(args.image).convert('RGB')

    # Create output directory
    output_dir = Path(args.output_dir) / args.model
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize model
    print(f"Initializing model: {args.model}")
    model = get_model(
        args.model,
        device=device,
        num_steps=args.num_steps,
        guidance_scale=args.guidance_scale
    )

    # Edit image
    print("Editing image...")
    start_time = time.time()
    edited_img = model.edit_image(
        source_img,
        args.source_prompt,
        args.target_prompt,
        seed=args.seed
    )
    inference_time = time.time() - start_time
    print(f"Inference time: {inference_time:.2f}s")

    # Save edited image
    image_name = Path(args.image).stem
    output_path = output_dir / f"{image_name}_edited.png"
    edited_img.save(output_path)
    print(f"Saved edited image to: {output_path}")

    # Evaluate
    results = {
        'model': args.model,
        'image': args.image,
        'source_prompt': args.source_prompt,
        'target_prompt': args.target_prompt,
        'inference_time': inference_time,
        'output_path': str(output_path)
    }

    if not args.skip_metrics:
        print("\nEvaluating edit quality...")
        # Ensure both images have the same size for evaluation
        if edited_img.size != source_img.size:
            edited_img = edited_img.resize(source_img.size, Image.LANCZOS)
        metrics = evaluate_edit(
            source_img,
            edited_img,
            args.source_prompt,
            args.target_prompt,
            device=device
        )
        results['metrics'] = metrics

        print("\n=== Results ===")
        print(f"LPIPS: {metrics['lpips']:.4f}")
        print(f"SSIM: {metrics['ssim']:.4f}")
        print(f"CLIP Directional Similarity: {metrics['clip_directional_sim']:.4f}")
        if metrics['image_reward'] is not None:
            print(f"ImageReward: {metrics['image_reward']:.4f}")
        print(f"Inference Time: {inference_time:.2f}s")

    # Save results
    results_path = output_dir / f"{image_name}_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to: {results_path}")

    # Cleanup
    model.cleanup()


if __name__ == '__main__':
    main()
