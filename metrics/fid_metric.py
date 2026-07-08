"""
FID (Fréchet Inception Distance) metric
Measures quality and diversity of generated images
Lower is better
"""
import torch
import numpy as np
from PIL import Image
from scipy import linalg
from torchvision.models import inception_v3
from torchvision import transforms
from typing import List, Union


class FIDMetric:
    def __init__(self, device: str = 'cuda'):
        """
        Initialize FID metric.

        Args:
            device: Device to run on
        """
        self.device = device
        self.inception = inception_v3(pretrained=True, transform_input=False).to(device)
        self.inception.eval()
        self.inception.fc = torch.nn.Identity()  # Remove final FC layer

        self.transform = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def get_activations(self, images: List[Union[Image.Image, np.ndarray]]) -> np.ndarray:
        """
        Get Inception activations for a list of images.

        Args:
            images: List of PIL Images or numpy arrays

        Returns:
            Activation features (numpy array)
        """
        activations = []

        with torch.no_grad():
            for img in images:
                if isinstance(img, np.ndarray):
                    img = Image.fromarray(img)

                img_tensor = self.transform(img).unsqueeze(0).to(self.device)
                act = self.inception(img_tensor)
                activations.append(act.cpu().numpy())

        return np.concatenate(activations, axis=0)

    def calculate_statistics(self, activations: np.ndarray):
        """
        Calculate mean and covariance of activations.

        Args:
            activations: Activation features

        Returns:
            Mean and covariance
        """
        mu = np.mean(activations, axis=0)
        sigma = np.cov(activations, rowvar=False)
        return mu, sigma

    def compute(
        self,
        real_images: List[Union[Image.Image, np.ndarray]],
        generated_images: List[Union[Image.Image, np.ndarray]]
    ) -> float:
        """
        Compute FID between real and generated images.

        Args:
            real_images: List of real images
            generated_images: List of generated images

        Returns:
            FID score (float)
        """
        # Get activations
        act_real = self.get_activations(real_images)
        act_gen = self.get_activations(generated_images)

        # Calculate statistics
        mu_real, sigma_real = self.calculate_statistics(act_real)
        mu_gen, sigma_gen = self.calculate_statistics(act_gen)

        # Calculate FID
        diff = mu_real - mu_gen
        covmean, _ = linalg.sqrtm(sigma_real.dot(sigma_gen), disp=False)

        if np.iscomplexobj(covmean):
            covmean = covmean.real

        fid = diff.dot(diff) + np.trace(sigma_real + sigma_gen - 2 * covmean)

        return float(fid)
