"""
Process MagicBrush dataset from git clone and convert to CSV format
"""
import os
import json
import csv
from pathlib import Path


def process_magicbrush_git():
    """
    Process MagicBrush dataset from git clone.
    """
    magicbrush_dir = "data/MagicBrush-main"

    # Check if data exists
    if not os.path.exists(magicbrush_dir):
        print(f"Error: {magicbrush_dir} not found!")
        return

    # Look for data files
    data_files = list(Path(magicbrush_dir).rglob("*.json"))

    if not data_files:
        print("No JSON data files found.")
        print("\nThe git repo doesn't contain the actual dataset images.")
        print("You need to download from Hugging Face:")
        print("https://huggingface.co/datasets/osunlp/MagicBrush")
        return

    print(f"Found {len(data_files)} data files")
    print("Files:", [f.name for f in data_files[:5]])


if __name__ == "__main__":
    process_magicbrush_git()
