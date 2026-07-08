"""
Base class for all image editing models
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import torch
from PIL import Image


class BaseEditingModel(ABC):
    """
    Abstract base class for image editing models.
    All models should inherit from this class and implement the edit_image method.
    """

    def __init__(self, device: str = "cuda", **kwargs):
        """
        Initialize the model.

        Args:
            device: Device to run the model on (cuda/cpu)
            **kwargs: Additional model-specific parameters
        """
        self.device = device
        self.model_name = self.__class__.__name__
        self.setup(**kwargs)

    @abstractmethod
    def setup(self, **kwargs):
        """
        Setup model-specific components (load weights, initialize pipeline, etc.)
        """
        pass

    @abstractmethod
    def edit_image(
        self,
        image: Image.Image,
        source_prompt: str,
        target_prompt: str,
        **kwargs
    ) -> Image.Image:
        """
        Edit an image according to the prompts.

        Args:
            image: Input PIL Image
            source_prompt: Text description of the source image
            target_prompt: Text description of the desired output
            **kwargs: Additional editing parameters

        Returns:
            Edited PIL Image
        """
        pass

    def preprocess_image(self, image: Image.Image, size: int = 512) -> Image.Image:
        """
        Preprocess image to standard size.

        Args:
            image: Input PIL Image
            size: Target size (default 512)

        Returns:
            Resized PIL Image
        """
        # Resize maintaining aspect ratio
        w, h = image.size
        if w > h:
            new_w, new_h = size, int(size * h / w)
        else:
            new_w, new_h = int(size * w / h), size
        return image.resize((new_w, new_h), Image.LANCZOS)

    def get_model_info(self) -> Dict[str, Any]:
        """
        Get model information for logging.

        Returns:
            Dictionary with model metadata
        """
        return {
            "name": self.model_name,
            "device": self.device,
        }

    def cleanup(self):
        """
        Cleanup resources (free GPU memory, etc.)
        """
        if hasattr(self, 'pipe'):
            del self.pipe
        torch.cuda.empty_cache()
