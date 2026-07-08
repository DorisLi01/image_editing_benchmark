"""
Download MagicBrush dataset from Hugging Face and convert to CSV format
"""
import os
import csv
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm


def download_and_convert_magicbrush():
    """
    Download MagicBrush dataset and convert to CSV format.
    """
    print("Loading MagicBrush dataset from Hugging Face...")

    # Load train split (publicly available)
    dataset = load_dataset("osunlp/MagicBrush", split="train")

    print(f"Loaded {len(dataset)} samples")

    # Create output directory
    output_dir = "data/magicbrush_processed"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(f"{output_dir}/images", exist_ok=True)

    # Prepare CSV data
    csv_data = []

    for idx, sample in enumerate(tqdm(dataset, desc="Processing samples")):
        try:
            # Get source image, instruction, and target image
            source_img = sample['source_img']
            instruction = sample['instruction']
            target_img = sample['target_img']

            # Save source image
            source_path = f"{output_dir}/images/source_{idx:05d}.png"
            source_img.save(source_path)

            # Save target image (for reference/evaluation)
            target_path = f"{output_dir}/images/target_{idx:05d}.png"
            target_img.save(target_path)

            # Add to CSV
            csv_data.append({
                'image_path': source_path,
                'source_prompt': '',  # MagicBrush doesn't have explicit source prompts
                'target_prompt': instruction,
                'target_image': target_path  # Ground truth for evaluation
            })

        except Exception as e:
            print(f"Error processing sample {idx}: {e}")
            continue

    # Write CSV
    csv_path = f"{output_dir}/magicbrush.csv"
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['image_path', 'source_prompt', 'target_prompt', 'target_image'])
        writer.writeheader()
        writer.writerows(csv_data)

    print(f"\nDataset converted successfully!")
    print(f"CSV file: {csv_path}")
    print(f"Total samples: {len(csv_data)}")
    print(f"\nYou can now run experiments with:")
    print(f"python run_batch.py --dataset {csv_path} --models masafusion instructp2p nti ...")


if __name__ == "__main__":
    download_and_convert_magicbrush()
