# Image Editing Benchmark Framework

A unified framework for evaluating image editing models with standardized metrics.

## Structure

```
image_editing_benchmark/
├── main.py                   # Single image editing entry point
├── run_batch.py             # Batch evaluation script
├── models/                  # Model implementations
│   ├── base_model.py       # Base model interface
│   ├── masafusion.py       # MasaFusion implementation
│   └── ...                 # Other models
├── metrics/                 # Evaluation metrics
│   ├── lpips_metric.py
│   ├── clip_similarity.py
│   ├── ssim_metric.py
│   ├── fid_metric.py
│   └── image_reward.py
├── configs/                 # Configuration files
├── data/                    # Test datasets
└── results/                 # Output results
```

## Installation

```bash
pip install torch torchvision
pip install diffusers transformers
pip install lpips clip scikit-image scipy pandas tqdm
pip install image-reward  # Optional, for ImageReward metric
```

## Usage

### Single Image Editing

```bash
python main.py \
  --model masafusion \
  --image data/test.png \
  --source_prompt "a cat sitting" \
  --target_prompt "a dog sitting" \
  --output_dir results \
  --gpu_id 0
```

### Batch Evaluation on Dataset

```bash
python run_batch.py \
  --dataset data/pie_bench.csv \
  --models masafusion sde_diffedit nti pnp \
  --output_dir results \
  --gpu_id 0
```

### Dataset Format

CSV file with columns:
- `image_path`: Path to source image
- `source_prompt`: Description of source image
- `target_prompt`: Description of desired edit

Example:
```csv
image_path,source_prompt,target_prompt
data/images/cat.png,"a cat sitting","a dog sitting"
data/images/house.png,"a red house","a blue house"
```

## Supported Models

- MasaFusion
- MasaCtrl
- SDE-DiffEdit
- NTI (Null-Text Inversion)
- PnP (Plug-and-Play)
- InstructP2P
- DiffEdit
- Imagic
- TokenFlow

## Evaluation Metrics

- **LPIPS**: Perceptual similarity (lower is better)
- **SSIM**: Structural similarity (higher is better)
- **CLIP Directional Similarity**: Text-image alignment (higher is better)
- **FID**: Image quality (lower is better)
- **ImageReward**: Human preference alignment (higher is better)
- **Inference Time**: Speed benchmark

## Adding New Models

1. Create a new file in `models/` (e.g., `my_model.py`)
2. Inherit from `BaseEditingModel`
3. Implement `setup()` and `edit_image()` methods
4. Register in `main.py` `get_model()` function

Example:

```python
from .base_model import BaseEditingModel

class MyModel(BaseEditingModel):
    def setup(self, **kwargs):
        # Load your model here
        pass
    
    def edit_image(self, image, source_prompt, target_prompt, **kwargs):
        # Implement editing logic
        return edited_image
```

## Results

Results are saved in:
- `results/{model_name}/{image_name}_edited.png` - Edited images
- `results/{model_name}/{image_name}_results.json` - Per-image metrics
- `results/{model_name}/aggregate_stats.json` - Aggregate statistics
- `results/comparison.csv` - Cross-model comparison

## Notes

- Default GPU: 0 (use `--gpu_id` to change)
- Default steps: 50 (use `--num_steps` to change)
- Default guidance scale: 7.5 (use `--guidance_scale` to change)
- Random seed: 42 (use `--seed` to change)
