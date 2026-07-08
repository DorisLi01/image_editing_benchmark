"""
Real MasaFusion model wrapper - Fixed implementation with proper attention fusion
"""
import sys
import os
sys.path.append('/home/lixiaotong/MasaCtrl')

import torch
from PIL import Image
import numpy as np
from diffusers import StableDiffusionPipeline, DDIMScheduler

from masactrl.masactrl_utils import regiter_attention_editor_diffusers
from masactrl.masafusion import MaSaFusion

from .base_model import BaseEditingModel


class MasaFusionModel(BaseEditingModel):
    def __init__(self, device: str = "cuda", **kwargs):
        """
        Initialize MasaFusion model.

        Args:
            device: Device to run on
            **kwargs: Additional parameters
        """
        super().__init__(device, **kwargs)

    def setup(self, **kwargs):
        """
        Setup MasaFusion pipeline with DDIM scheduler.
        """
        model_id = kwargs.get('model_id', '/home/lixiaotong/MasaCtrl/models/stable-diffusion-v1-5')

        print(f"Loading MasaFusion from {model_id}")

        # Check if local model exists
        if not os.path.exists(model_id):
            print(f"Local model not found, using default")
            model_id = 'runwayml/stable-diffusion-v1-5'

        # Load Stable Diffusion pipeline
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
            safety_checker=None
        ).to(self.device)

        # Use DDIM scheduler
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)

        # Parameters
        self.num_steps = kwargs.get('num_steps', 50)
        self.guidance_scale = kwargs.get('guidance_scale', 7.5)

        # MasaFusion specific parameters
        self.fusion_start_step = kwargs.get('fusion_start_step', 4)
        self.fusion_start_layer = kwargs.get('fusion_start_layer', 10)

    @torch.no_grad()
    def ddim_inversion(
        self,
        image: Image.Image,
        prompt: str,
        num_inference_steps: int = 50
    ) -> torch.Tensor:
        """
        DDIM inversion to get the initial noisy latent.

        Args:
            image: Source PIL image
            prompt: Source prompt for inversion
            num_inference_steps: Number of inversion steps

        Returns:
            Inverted noisy latents
        """
        # Encode image to latent space
        image_tensor = torch.from_numpy(np.array(image)).float() / 127.5 - 1.0
        image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0).to(
            device=self.device,
            dtype=self.pipe.vae.dtype
        )

        latents = self.pipe.vae.encode(image_tensor).latent_dist.sample()
        latents = latents * self.pipe.vae.config.scaling_factor

        # Encode prompt
        text_inputs = self.pipe.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_embeddings = self.pipe.text_encoder(text_inputs.input_ids.to(self.device))[0]

        # Set timesteps for inversion
        self.pipe.scheduler.set_timesteps(num_inference_steps, device=self.device)
        timesteps = reversed(self.pipe.scheduler.timesteps)

        latent = latents

        # Inversion loop (add noise step by step)
        for t in timesteps:
            noise_pred = self.pipe.unet(
                latent, t, encoder_hidden_states=text_embeddings
            ).sample

            # Inverse DDIM step
            alpha_prod_t = self.pipe.scheduler.alphas_cumprod[t]
            beta_prod_t = 1 - alpha_prod_t

            pred_original_sample = (latent - beta_prod_t ** 0.5 * noise_pred) / alpha_prod_t ** 0.5

            # Get next (more noisy) timestep
            prev_t = t - self.pipe.scheduler.config.num_train_timesteps // num_inference_steps
            alpha_prod_t_prev = self.pipe.scheduler.alphas_cumprod[prev_t] if prev_t >= 0 else self.pipe.scheduler.final_alpha_cumprod

            pred_sample_direction = (1 - alpha_prod_t_prev) ** 0.5 * noise_pred
            latent = alpha_prod_t_prev ** 0.5 * pred_original_sample + pred_sample_direction

        return latent

    @torch.no_grad()
    def edit_image(
        self,
        image: Image.Image,
        source_prompt: str,
        target_prompt: str,
        **kwargs
    ) -> Image.Image:
        """
        Edit image using MasaFusion with DDIM inversion and attention fusion.

        Args:
            image: Source PIL image
            source_prompt: Description of source image
            target_prompt: Description of desired edit
            **kwargs: Additional parameters (seed, etc.)

        Returns:
            Edited PIL image
        """
        seed = kwargs.get('seed', 42)
        generator = torch.Generator(device=self.device).manual_seed(seed)

        print(f"MasaFusion editing: '{source_prompt}' -> '{target_prompt}'")

        # Preprocess image
        image = self.preprocess_image(image)

        # Step 1: DDIM Inversion with source prompt
        print("Running DDIM inversion...")
        inverted_latent = self.ddim_inversion(image, source_prompt, self.num_steps)

        # Step 2: Register MasaFusion editor
        editor = MaSaFusion(
            start_step=self.fusion_start_step,
            start_layer=self.fusion_start_layer
        )
        regiter_attention_editor_diffusers(self.pipe.unet, editor)

        # Step 3: Generate with target prompt
        print("Generating with attention fusion...")

        # Get target embeddings
        text_inputs = self.pipe.tokenizer(
            target_prompt,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        target_embeddings = self.pipe.text_encoder(text_inputs.input_ids.to(self.device))[0]

        # Denoise from inverted latent
        self.pipe.scheduler.set_timesteps(self.num_steps, device=self.device)
        latent = inverted_latent

        for t in self.pipe.scheduler.timesteps:
            # Expand latent for classifier-free guidance
            latent_model_input = torch.cat([latent] * 2)
            latent_model_input = self.pipe.scheduler.scale_model_input(latent_model_input, t)

            # Get unconditional embeddings for CFG
            uncond_input = self.pipe.tokenizer(
                "",
                padding="max_length",
                max_length=self.pipe.tokenizer.model_max_length,
                return_tensors="pt",
            )
            uncond_embeddings = self.pipe.text_encoder(uncond_input.input_ids.to(self.device))[0]

            # Concatenate for CFG
            text_embeddings = torch.cat([uncond_embeddings, target_embeddings])

            # Predict noise
            noise_pred = self.pipe.unet(
                latent_model_input,
                t,
                encoder_hidden_states=text_embeddings
            ).sample

            # Perform classifier-free guidance
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + self.guidance_scale * (noise_pred_text - noise_pred_uncond)

            # Compute previous noisy sample
            latent = self.pipe.scheduler.step(noise_pred, t, latent, generator=generator).prev_sample

        # Decode latent to image
        latent = 1 / self.pipe.vae.config.scaling_factor * latent
        image_tensor = self.pipe.vae.decode(latent).sample

        # Convert to PIL image
        image_tensor = (image_tensor / 2 + 0.5).clamp(0, 1)
        image_np = image_tensor.cpu().permute(0, 2, 3, 1).float().numpy()[0]
        edited_image = Image.fromarray((image_np * 255).astype(np.uint8))

        return edited_image
