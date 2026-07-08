"""
ImageReward metric
Measures human preference alignment
Higher is better
"""
import torch
from PIL import Image
import numpy as np
from typing import Union


class ImageRewardMetric:
    def __init__(self, device: str = 'cuda'):
        """
        Initialize ImageReward metric.

        Args:
            device: Device to run on
        """
        self.device = device
        try:
            import ImageReward as RM
            self.model = RM.load("ImageReward-v1.0", device=device)
        except ImportError:
            print("Warning: ImageReward not installed. Install with: pip install image-reward")
            self.model = None

    def compute(
        self,
        image: Union[Image.Image, np.ndarray],
        prompt: str
    ) -> float:
        """
        Compute ImageReward score for an image given a prompt.

        Args:
            image: Image (PIL Image or numpy array)
            prompt: Text prompt describing the image

        Returns:
            ImageReward score (float)
        """
        if self.model is None:
            raise RuntimeError("ImageReward model not loaded")

        # Convert to PIL if needed
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        # Compute reward
        with torch.no_grad():
            score = self.model.score(prompt, image)

        return float(score)
