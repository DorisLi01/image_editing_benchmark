"""
Blended Diffusion model wrapper
Blended latent diffusion for text-driven editing of natural images
"""
import torch
from PIL import Image
import numpy as np
from diffusers import StableDiffusionInpaintPipeline, DDIMScheduler
import torch.nn.functional as F

from .base_model import BaseEditingModel


class BlendedDiffusionModel(BaseEditingModel):
    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device, **kwargs)

    def setup(self, **kwargs):
        """
        Setup Blended Diffusion pipeline.
        """
        model_id = kwargs.get('model_id', '/home/lixiaotong/MasaCtrl/models/stable-diffusion-v1-5')

        print(f"Loading Blended Diffusion from {model_id}")

        # Load Stable Diffusion Inpainting pipeline
        # Blended Diffusion uses masked editing
        try:
            self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
                "runwayml/stable-diffusion-inpainting",
                torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
                safety_checker=None
            ).to(self.device)
        except:
            # Fallback to regular SD
            from diffusers import StableDiffusionPipeline
            self.pipe = StableDiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
                safety_checker=None
            ).to(self.device)
            self.use_inpainting = False
        else:
            self.use_inpainting = True

        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)

        # Parameters
        self.num_steps = kwargs.get('num_steps', 50)
        self.guidance_scale = kwargs.get('guidance_scale', 7.5)

    def create_blend_mask(self, image):
        """
        Create a simple center-focused mask for blending.
        Blended Diffusion requires a mask to determine editing region.
        """
        h, w = image.size[1], image.size[0]

        # Create a center mask (can be customized)
        mask = np.zeros((h, w), dtype=np.float32)

        # Central region
        mask[h//4:3*h//4, w//4:3*w//4] = 1.0

        # Apply Gaussian blur for smooth blending
        from scipy.ndimage import gaussian_filter
        mask = gaussian_filter(mask, sigma=h//8)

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
        Edit image using Blended Diffusion with mask-based blending.
        """
        seed = kwargs.get('seed', 42)
        generator = torch.Generator(device=self.device).manual_seed(seed)

        print(f"Blended Diffusion editing: '{source_prompt}' -> '{target_prompt}'")

        # Preprocess image
        image = self.preprocess_image(image)

        # Create blending mask
        mask = self.create_blend_mask(image)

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
            # Fallback: use img2img with manual blending
            from diffusers import StableDiffusionImg2ImgPipeline

            # Convert to img2img pipeline
            img2img_pipe = StableDiffusionImg2ImgPipeline(
                vae=self.pipe.vae,
                text_encoder=self.pipe.text_encoder,
                tokenizer=self.pipe.tokenizer,
                unet=self.pipe.unet,
                scheduler=self.pipe.scheduler,
                safety_checker=None,
                feature_extractor=None,
            )

            with torch.no_grad():
                output = img2img_pipe(
                    prompt=target_prompt,
                    image=image,
                    strength=0.7,
                    num_inference_steps=self.num_steps,
                    guidance_scale=self.guidance_scale,
                    generator=generator
                )

            # Apply mask blending
            edited = output.images[0]
            edited_array = np.array(edited)
            original_array = np.array(image)
            mask_array = np.array(mask) / 255.0

            # Blend
            blended = (
                mask_array[..., None] * edited_array +
                (1 - mask_array[..., None]) * original_array
            )

            edited_image = Image.fromarray(blended.astype(np.uint8))
            return edited_image

        edited_image = output.images[0]

        return edited_image
