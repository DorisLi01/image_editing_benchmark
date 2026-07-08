"""
Model validation script - Test all models before running full evaluation.

Usage:
    python validate_models.py --quick_test
"""
import argparse
from pathlib import Path
import torch
from PIL import Image
import numpy as np
import sys

from main import get_model


def discover_models():
    """Auto-discover all available models."""
    models_dir = Path(__file__).parent / 'models'
    model_files = models_dir.glob('*.py')

    exclude = {'base_model.py', '__init__.py', 'masafusion_simple.py'}

    models = []
    for f in model_files:
        if f.name not in exclude:
            model_name = f.stem
            models.append(model_name)

    return sorted(models)


def create_test_image():
    """Create a simple test image."""
    img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    return Image.fromarray(img)


def validate_models(quick_test=False, device='cuda'):
    """
    Validate all models by attempting to load and run them.

    Args:
        quick_test: If True, only test loading. If False, run a full edit.
        device: Device to test on
    """
    print("="*80)
    print("MODEL VALIDATION")
    print("="*80)

    models = discover_models()
    print(f"\nFound {len(models)} models to validate\n")

    results = {
        'success': [],
        'failed': [],
        'errors': {}
    }

    test_image = create_test_image()
    source_prompt = "a cat"
    target_prompt = "a dog"

    for i, model_name in enumerate(models, 1):
        print(f"[{i}/{len(models)}] Testing {model_name}...", end=" ")
        sys.stdout.flush()

        try:
            # Test loading
            model = get_model(model_name, device=device, num_steps=10)

            if not quick_test:
                # Test editing
                edited = model.edit_image(
                    test_image,
                    source_prompt,
                    target_prompt,
                    seed=42
                )

                # Verify output
                if not isinstance(edited, Image.Image):
                    raise ValueError(f"Expected PIL Image, got {type(edited)}")

            # Cleanup
            model.cleanup()
            torch.cuda.empty_cache()

            print("✓ PASS")
            results['success'].append(model_name)

        except Exception as e:
            print(f"✗ FAIL: {str(e)}")
            results['failed'].append(model_name)
            results['errors'][model_name] = str(e)

    # Summary
    print("\n" + "="*80)
    print("VALIDATION SUMMARY")
    print("="*80)
    print(f"\nTotal: {len(models)}")
    print(f"Passed: {len(results['success'])} ✓")
    print(f"Failed: {len(results['failed'])} ✗")

    if results['success']:
        print(f"\n✓ Working models ({len(results['success'])}):")
        for m in results['success']:
            print(f"  - {m}")

    if results['failed']:
        print(f"\n✗ Failed models ({len(results['failed'])}):")
        for m in results['failed']:
            print(f"  - {m}: {results['errors'][m]}")

    print("\n" + "="*80)

    if results['failed']:
        print("⚠ Some models failed validation. Fix errors before running full benchmark.")
        return False
    else:
        print("✓ All models passed validation! Ready for full benchmark.")
        return True


def main():
    parser = argparse.ArgumentParser(description='Validate Image Editing Models')
    parser.add_argument('--quick_test', action='store_true',
                        help='Only test model loading (faster)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to test on')

    args = parser.parse_args()

    success = validate_models(
        quick_test=args.quick_test,
        device=args.device
    )

    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
