"""
SSIM (Structural Similarity Index) metric
Measures structural similarity between images
Higher is better (range 0-1)
"""
from skimage.metrics import structural_similarity as ssim
from PIL import Image
import numpy as np
from typing import Union


class SSIMMetric:
    def __init__(self):
        """
        Initialize SSIM metric.
        """
        pass

    def compute(
        self,
        img1: Union[Image.Image, np.ndarray],
        img2: Union[Image.Image, np.ndarray],
        multichannel: bool = True
    ) -> float:
        """
        Compute SSIM between two images.

        Args:
            img1: First image (PIL Image or numpy array)
            img2: Second image (PIL Image or numpy array)
            multichannel: Whether to compute SSIM for each channel

        Returns:
            SSIM score (float, 0-1)
        """
        # Convert to numpy arrays
        if isinstance(img1, Image.Image):
            img1 = np.array(img1)
        if isinstance(img2, Image.Image):
            img2 = np.array(img2)

        # Ensure same size
        if img1.shape != img2.shape:
            raise ValueError(f"Image shapes must match: {img1.shape} vs {img2.shape}")

        # Compute SSIM
        if len(img1.shape) == 3 and multichannel:
            score = ssim(img1, img2, multichannel=True, channel_axis=2, data_range=255)
        else:
            score = ssim(img1, img2, data_range=255)

        return float(score)
