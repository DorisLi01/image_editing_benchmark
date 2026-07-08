"""
Generate image editing tasks from COCO val2017 dataset
Creates random editing instructions for testing
"""
import os
import csv
import random
from pathlib import Path
from PIL import Image


# Simple editing templates
EDIT_TEMPLATES = [
    ("a {obj}", "a {obj} made of gold"),
    ("a {obj}", "a {obj} in winter"),
    ("a {obj}", "a {obj} at night"),
    ("a {obj}", "a colorful {obj}"),
    ("a {obj}", "a miniature {obj}"),
    ("a photo of {obj}", "a painting of {obj}"),
    ("a {obj}", "a {obj} in the rain"),
    ("a {obj}", "a futuristic {obj}"),
    ("a {obj}", "an old {obj}"),
    ("a {obj}", "a {obj} in autumn"),
]

OBJECTS = [
    "dog", "cat", "person", "car", "bird", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "bus", "train", "truck",
    "boat", "bench", "chair", "table", "couch", "bed", "plant",
    "flower", "tree", "building", "house", "street", "road", "bicycle"
]


def generate_coco_editing_dataset(num_samples=500):
    """
    Generate editing dataset from COCO val2017.

    Args:
        num_samples: Number of samples to generate
    """
    coco_dir = "data/val2017"
    output_dir = "data/coco_editing"

    if not os.path.exists(coco_dir):
        print(f"Error: {coco_dir} not found!")
        print("Please ensure val2017 images are in data/val2017/")
        return

    # Get all COCO images
    image_files = list(Path(coco_dir).glob("*.jpg"))

    if len(image_files) == 0:
        print(f"No images found in {coco_dir}")
        return

    print(f"Found {len(image_files)} images in COCO val2017")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Sample images
    num_samples = min(num_samples, len(image_files))
    sampled_images = random.sample(image_files, num_samples)

    # Generate editing tasks
    csv_data = []

    for img_path in sampled_images:
        # Random object and edit template
        obj = random.choice(OBJECTS)
        src_template, tgt_template = random.choice(EDIT_TEMPLATES)

        source_prompt = src_template.format(obj=obj)
        target_prompt = tgt_template.format(obj=obj)

        csv_data.append({
            'image_path': str(img_path),
            'source_prompt': source_prompt,
            'target_prompt': target_prompt
        })

    # Write CSV
    csv_path = f"{output_dir}/coco_editing_{num_samples}.csv"
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['image_path', 'source_prompt', 'target_prompt'])
        writer.writeheader()
        writer.writerows(csv_data)

    print(f"\n✅ Dataset generated successfully!")
    print(f"CSV file: {csv_path}")
    print(f"Total samples: {len(csv_data)}")
    print(f"\nYou can now run experiments with:")
    print(f"python run_batch.py --dataset {csv_path} --models masafusion instructp2p nti pnp ...")


if __name__ == "__main__":
    # Generate datasets of different sizes
    print("Generating COCO editing datasets...")

    # Small test set
    print("\n[1/3] Generating small test set (50 samples)...")
    generate_coco_editing_dataset(50)

    # Medium set
    print("\n[2/3] Generating medium set (200 samples)...")
    generate_coco_editing_dataset(200)

    # Large set
    print("\n[3/3] Generating large set (500 samples)...")
    generate_coco_editing_dataset(500)

    print("\n✅ All datasets generated!")
