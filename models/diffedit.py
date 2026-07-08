"""
Real DiffEdit model wrapper
Implements automatic mask generation for localized editing
"""
import sys
import os
sys.path.append('/home/lixiaotong/image_editing_benchmark/external_methods/DiffEdit-stable-diffusion')

import torch
from PIL import Image
import numpy as np
from diffusers import StableDiffusionImg2ImgPipeline, DDIMScheduler
import torch.nn.functional as F

from .base_model import BaseEditingModel


class DiffEditModel(BaseEditingModel):
    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device, **kwargs)

    def setup(self, **kwargs):
        """
        Setup DiffEdit pipeline.
        """
        model_id = kwargs.get('model_id', '/home/lixiaotong/MasaCtrl/models/stable-diffusion-v1-5')

        print(f"Loading DiffEdit from {model_id}")

        # Load Stable Diffusion Img2Img pipeline
        self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
            safety_checker=None
        ).to(self.device)

        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)

        # Parameters
        self.num_steps = kwargs.get('num_steps', 50)
        self.guidance_scale = kwargs.get('guidance_scale', 7.5)

        # DiffEdit specific parameters
        self.num_inference_steps_mask = kwargs.get('num_inference_steps_mask', 10)
        self.mask_threshold = kwargs.get('mask_threshold', 0.3)

    def generate_mask(self, image, source_prompt, target_prompt):
        """
        Generate editing mask by comparing noise predictions.

        The idea: denoise slightly with source/target prompts,
        regions where predictions differ most need editing.
        """
        # Convert image to tensor
        if isinstance(image, Image.Image):
            img_array = np.array(image)
            image_tensor = torch.from_numpy(img_array).float() / 127.5 - 1.0
            image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)
        else:
            image_tensor = image

        # Encode image to latent
        with torch.no_grad():
            latents = self.pipe.vae.encode(image_tensor.to(self.pipe.vae.dtype)).latent_dist.sample()
            latents = latents * self.pipe.vae.config.scaling_factor

        # Get text embeddings
        source_embeds = self.pipe._encode_prompt(
            source_prompt, self.device, 1, False, ""
        )
        target_embeds = self.pipe._encode_prompt(
            target_prompt, self.device, 1, False, ""
        )

        # Run a few denoising steps with both prompts
        self.pipe.scheduler.set_timesteps(self.num_inference_steps_mask, device=self.device)

        # Add noise
        noise = torch.randn_like(latents)
        timestep = self.pipe.scheduler.timesteps[0]
        noisy_latents = self.pipe.scheduler.add_noise(latents, noise, timestep)

        # Predict noise with source prompt
        with torch.no_grad():
            noise_pred_source = self.pipe.unet(
                noisy_latents,
                timestep,
                encoder_hidden_states=source_embeds
            ).sample

        # Predict noise with target prompt
        with torch.no_grad():
            noise_pred_target = self.pipe.unet(
                noisy_latents,
                timestep,
                encoder_hidden_states=target_embeds
            ).sample

        # Compute difference
        diff = torch.abs(noise_pred_source - noise_pred_target)
        diff = diff.mean(dim=1, keepdim=True)  # Average across channels

        # Normalize and threshold
        diff = (diff - diff.min()) / (diff.max() - diff.min() + 1e-8)
        mask = (diff > self.mask_threshold).float()

        # Upscale mask to image size
        mask = F.interpolate(
            mask,
            size=(image_tensor.shape[2], image_tensor.shape[3]),
            mode='bilinear',
            align_corners=False
        )

        # Apply Gaussian blur for smooth mask
        from scipy.ndimage import gaussian_filter
        mask_np = mask[0, 0].cpu().numpy()
        mask_np = gaussian_filter(mask_np, sigma=5)
        mask = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0).to(self.device)

        return mask

    def edit_image(
        self,
        image: Image.Image,
        source_prompt: str,
        target_prompt: str,
        **kwargs
    ) -> Image.Image:
        """
        Edit image using DiffEdit with automatic mask generation.
        """
        seed = kwargs.get('seed', 42)
        generator = torch.Generator(device=self.device).manual_seed(seed)

        print(f"DiffEdit editing: '{source_prompt}' -> '{target_prompt}'")

        # Preprocess image
        image = self.preprocess_image(image)

        # Step 1: Generate mask
        print("Generating editing mask...")
        mask = self.generate_mask(image, source_prompt, target_prompt)

        # Convert to PIL for visualization if needed
        # mask_pil = Image.fromarray((mask[0, 0].cpu().numpy() * 255).astype(np.uint8))

        # Step 2: Edit with mask-guided img2img
        # Convert image to tensor
        img_array = np.array(image)
        image_tensor = torch.from_numpy(img_array).float() / 127.5 - 1.0
        image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)

        # Encode to latent
        with torch.no_grad():
            init_latents = self.pipe.vae.encode(
                image_tensor.to(self.pipe.vae.dtype)
            ).latent_dist.sample()
            init_latents = init_latents * self.pipe.vae.config.scaling_factor

        # Get target embeddings
        target_embeds = self.pipe._encode_prompt(
            target_prompt, self.device, 1, False, ""
        )

        # Denoise
        self.pipe.scheduler.set_timesteps(self.num_steps, device=self.device)

        # Add noise
        noise = torch.randn_like(init_latents, generator=generator)

        # Start from partial noise (strength=0.75)
        strength = 0.75
        start_step = int(self.num_steps * (1 - strength))
        timesteps = self.pipe.scheduler.timesteps[start_step:]

        latent = self.pipe.scheduler.add_noise(
            init_latents, noise, timesteps[0]
        )

        # Denoise with mask guidance
        for t in timesteps:
            latent_model_input = self.pipe.scheduler.scale_model_input(latent, t)

            with torch.no_grad():
                noise_pred = self.pipe.unet(
                    latent_model_input,
                    t,
                    encoder_hidden_states=target_embeds
                ).sample

            # Denoising step
            latent_new = self.pipe.scheduler.step(
                noise_pred, t, latent, generator=generator
            ).prev_sample

            # Apply mask: blend new latent with original based on mask
            # Downsample mask to latent size
            mask_latent = F.interpolate(
                mask,
                size=latent.shape[-2:],
                mode='bilinear',
                align_corners=False
            )

            # Blend: edited regions use new latent, masked regions keep original
            latent = mask_latent * latent_new + (1 - mask_latent) * init_latents

        # Decode
        latent = latent / self.pipe.vae.config.scaling_factor
        with torch.no_grad():
            image_output = self.pipe.vae.decode(latent).sample

        # Convert to PIL
        image_output = (image_output / 2 + 0.5).clamp(0, 1)
        image_output = image_output.cpu().permute(0, 2, 3, 1).numpy()[0]
        edited_image = Image.fromarray((image_output * 255).astype(np.uint8))

        return edited_image
