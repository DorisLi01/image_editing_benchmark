"""
GLIDE model wrapper
Guided Language to Image Diffusion for Generation and Editing
"""
import torch
from PIL import Image
import numpy as np
from diffusers import StableDiffusionInpaintPipeline, DDIMScheduler

from .base_model import BaseEditingModel


class GLIDEModel(BaseEditingModel):
    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device, **kwargs)

    def setup(self, **kwargs):
        """
        Setup GLIDE-style pipeline.
        GLIDE uses inpainting for editing.
        """
        model_id = kwargs.get('model_id', '/home/lixiaotong/MasaCtrl/models/stable-diffusion-v1-5')

        print(f"Loading GLIDE from {model_id}")

        # Try to load inpainting model
        try:
            self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
                "runwayml/stable-diffusion-inpainting",
                torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
                safety_checker=None
            ).to(self.device)
            self.use_inpainting = True
        except:
            # Fallback to img2img
            from diffusers import StableDiffusionImg2ImgPipeline
            self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
                safety_checker=None
            ).to(self.device)
            self.use_inpainting = False

        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)

        # Parameters
        self.num_steps = kwargs.get('num_steps', 50)
        self.guidance_scale = kwargs.get('guidance_scale', 7.5)

    def create_mask(self, image):
        """
        Create a mask for GLIDE-style editing.
        GLIDE uses full image editing, so mask is often all ones or center-focused.
        """
        h, w = image.size[1], image.size[0]

        # Full mask (edit entire image)
        mask = np.ones((h, w), dtype=np.float32)

        # Or center-focused mask
        # mask = np.zeros((h, w), dtype=np.float32)
        # mask[h//6:5*h//6, w//6:5*w//6] = 1.0

        # Apply Gaussian blur
        from scipy.ndimage import gaussian_filter
        mask = gaussian_filter(mask, sigma=h//10)

        # Normalize
        mask = mask / mask.max()

        mask_pil = Image.fromarray((mask * 255).astype(np.uint8))

        return mask_pil

    def edit_image(
        self,
        image: Image.Image,
        source_prompt: str,
        target_prompt: str,
        **kwargs
    ) -> Image.Image:
        """
        Edit image using GLIDE-style guided diffusion.
        """
        seed = kwargs.get('seed', 42)
        generator = torch.Generator(device=self.device).manual_seed(seed)

        print(f"GLIDE editing: '{source_prompt}' -> '{target_prompt}'")

        # Preprocess image
        image = self.preprocess_image(image)

        # Create mask
        mask = self.create_mask(image)

        if self.use_inpainting:
            # Use inpainting pipeline
            with torch.no_grad():
                output = self.pipe(
                    prompt=target_prompt,
                    image=image,
                    mask_image=mask,
                    num_inference_steps=self.num_steps,
                    guidance_scale=self.guidance_scale,
                    generator=generator
                )
        else:
            # Fallback to img2img
            with torch.no_grad():
                output = self.pipe(
                    prompt=target_prompt,
                    image=image,
                    strength=0.75,
                    num_inference_steps=self.num_steps,
                    guidance_scale=self.guidance_scale,
                    generator=generator
                )

        edited_image = output.images[0]

        return edited_image
