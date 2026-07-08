"""
LPIPS (Learned Perceptual Image Patch Similarity) metric
Measures perceptual similarity between images
Lower is better (more similar)
"""
import torch
import lpips
from PIL import Image
import numpy as np
from typing import Union


class LPIPSMetric:
    def __init__(self, net: str = 'alex', device: str = 'cuda'):
        """
        Initialize LPIPS metric.

        Args:
            net: Network to use ('alex', 'vgg', 'squeeze')
            device: Device to run on
        """
        self.loss_fn = lpips.LPIPS(net=net).to(device)
        self.device = device

    def compute(self, img1: Union[Image.Image, np.ndarray],
                img2: Union[Image.Image, np.ndarray]) -> float:
        """
        Compute LPIPS distance between two images.

        Args:
            img1: First image (PIL Image or numpy array)
            img2: Second image (PIL Image or numpy array)

        Returns:
            LPIPS distance (float)
        """
        # Convert to tensors
        if isinstance(img1, Image.Image):
            img1 = np.array(img1)
        if isinstance(img2, Image.Image):
            img2 = np.array(img2)

        # Normalize to [-1, 1]
        img1 = torch.from_numpy(img1).permute(2, 0, 1).float() / 255.0 * 2 - 1
        img2 = torch.from_numpy(img2).permute(2, 0, 1).float() / 255.0 * 2 - 1

        # Add batch dimension
        img1 = img1.unsqueeze(0).to(self.device)
        img2 = img2.unsqueeze(0).to(self.device)

        # Compute LPIPS
        with torch.no_grad():
            distance = self.loss_fn(img1, img2)

        return distance.item()
