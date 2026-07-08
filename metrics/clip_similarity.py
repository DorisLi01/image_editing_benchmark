"""
CLIP Directional Similarity metric
Measures how well the edit direction aligns with the text prompt change
Higher is better
"""
import torch
import clip
from PIL import Image
import numpy as np
from typing import Union


class CLIPDirectionalSimilarity:
    def __init__(self, device: str = 'cuda'):
        """
        Initialize CLIP Directional Similarity metric.

        Args:
            device: Device to run on
        """
        self.device = device
        self.model, self.preprocess = clip.load("ViT-B/32", device=device)

    def compute(
        self,
        source_img: Union[Image.Image, np.ndarray],
        edited_img: Union[Image.Image, np.ndarray],
        source_prompt: str,
        target_prompt: str
    ) -> float:
        """
        Compute CLIP directional similarity.

        Args:
            source_img: Original image
            edited_img: Edited image
            source_prompt: Source text prompt
            target_prompt: Target text prompt

        Returns:
            Directional similarity score (float)
        """
        # Convert to PIL if needed
        if isinstance(source_img, np.ndarray):
            source_img = Image.fromarray(source_img)
        if isinstance(edited_img, np.ndarray):
            edited_img = Image.fromarray(edited_img)

        # Preprocess images
        source_img_tensor = self.preprocess(source_img).unsqueeze(0).to(self.device)
        edited_img_tensor = self.preprocess(edited_img).unsqueeze(0).to(self.device)

        # Tokenize text
        source_text = clip.tokenize([source_prompt]).to(self.device)
        target_text = clip.tokenize([target_prompt]).to(self.device)

        with torch.no_grad():
            # Get image features
            source_img_features = self.model.encode_image(source_img_tensor)
            edited_img_features = self.model.encode_image(edited_img_tensor)

            # Get text features
            source_text_features = self.model.encode_text(source_text)
            target_text_features = self.model.encode_text(target_text)

            # Normalize features
            source_img_features = source_img_features / source_img_features.norm(dim=-1, keepdim=True)
            edited_img_features = edited_img_features / edited_img_features.norm(dim=-1, keepdim=True)
            source_text_features = source_text_features / source_text_features.norm(dim=-1, keepdim=True)
            target_text_features = target_text_features / target_text_features.norm(dim=-1, keepdim=True)

            # Compute directional similarity
            img_direction = edited_img_features - source_img_features
            text_direction = target_text_features - source_text_features

            img_direction = img_direction / img_direction.norm(dim=-1, keepdim=True)
            text_direction = text_direction / text_direction.norm(dim=-1, keepdim=True)

            directional_similarity = (img_direction * text_direction).sum()

        return directional_similarity.item()
