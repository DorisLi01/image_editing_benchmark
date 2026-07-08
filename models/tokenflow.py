"""
Real TokenFlow model wrapper
Implements token correspondence for consistent editing
"""
import sys
import os
sys.path.append('/home/lixiaotong/image_editing_benchmark/external_methods/TokenFlow')

import torch
from PIL import Image
import numpy as np
from diffusers import StableDiffusionImg2ImgPipeline, DDIMScheduler
import torch.nn.functional as F

from .base_model import BaseEditingModel


class TokenFlowModel(BaseEditingModel):
    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device, **kwargs)

    def setup(self, **kwargs):
        """
        Setup TokenFlow pipeline.
        """
        model_id = kwargs.get('model_id', '/home/lixiaotong/MasaCtrl/models/stable-diffusion-v1-5')

        print(f"Loading TokenFlow from {model_id}")

        # Load Stable Diffusion pipeline
        self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
            safety_checker=None
        ).to(self.device)

        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)

        # Parameters
        self.num_steps = kwargs.get('num_steps', 50)
        self.guidance_scale = kwargs.get('guidance_scale', 7.5)

    def extract_features(self, latent, timestep, text_embeds):
        """
        Extract features (tokens) from UNet intermediate layers.
        """
        # Run UNet and collect intermediate features
        features = []

        def hook_fn(module, input, output):
            features.append(output)

        # Register hooks on decoder layers
        hooks = []
        for name, module in self.pipe.unet.named_modules():
            if 'up_blocks' in name and 'resnets' in name:
                hooks.append(module.register_forward_hook(hook_fn))

        # Forward pass
        with torch.no_grad():
            _ = self.pipe.unet(
                latent,
                timestep,
                encoder_hidden_states=text_embeds
            )

        # Remove hooks
        for hook in hooks:
            hook.remove()

        return features

    def compute_correspondence(self, features_src, features_tgt):
        """
        Compute token correspondence between source and target features.
        """
        correspondences = []

        for feat_src, feat_tgt in zip(features_src, features_tgt):
            # Flatten spatial dimensions
            b, c, h, w = feat_src.shape
            feat_src_flat = feat_src.view(b, c, -1)  # [B, C, H*W]
            feat_tgt_flat = feat_tgt.view(b, c, -1)

            # Compute cosine similarity
            feat_src_norm = F.normalize(feat_src_flat, dim=1)
            feat_tgt_norm = F.normalize(feat_tgt_flat, dim=1)

            # Similarity matrix [H*W, H*W]
            similarity = torch.bmm(
                feat_src_norm.permute(0, 2, 1),
                feat_tgt_norm
            )

            # Find best matches
            matches = similarity.argmax(dim=2)

            correspondences.append(matches)

        return correspondences

    def apply_correspondence(self, latent_tgt, latent_src, correspondences):
        """
        Apply token correspondence to transfer structure.
        """
        # Simple implementation: blend latents based on correspondence
        # In full TokenFlow, this would propagate through all layers

        b, c, h, w = latent_tgt.shape

        # Flatten
        latent_tgt_flat = latent_tgt.view(b, c, -1)
        latent_src_flat = latent_src.view(b, c, -1)

        # Use first correspondence (simplified)
        if len(correspondences) > 0:
            matches = correspondences[0]

            # Gather from source using matches
            matched_latent = torch.gather(
                latent_src_flat,
                2,
                matches.unsqueeze(1).expand(-1, c, -1)
            )

            # Blend with target latent
            alpha = 0.3  # Correspondence strength
            latent_blend = alpha * matched_latent + (1 - alpha) * latent_tgt_flat

            latent_blend = latent_blend.view(b, c, h, w)
        else:
            latent_blend = latent_tgt

        return latent_blend

    def edit_image(
        self,
        image: Image.Image,
        source_prompt: str,
        target_prompt: str,
        **kwargs
    ) -> Image.Image:
        """
        Edit image using TokenFlow with token correspondence.
        """
        seed = kwargs.get('seed', 42)
        generator = torch.Generator(device=self.device).manual_seed(seed)

        print(f"TokenFlow editing: '{source_prompt}' -> '{target_prompt}'")

        # Preprocess image
        image = self.preprocess_image(image)

        # Convert to tensor
        img_array = np.array(image)
        image_tensor = torch.from_numpy(img_array).float() / 127.5 - 1.0
        image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)

        # Encode to latent
        with torch.no_grad():
            init_latents = self.pipe.vae.encode(
                image_tensor.to(self.pipe.vae.dtype)
            ).latent_dist.sample()
            init_latents = init_latents * self.pipe.vae.config.scaling_factor

        # Get embeddings
        source_embeds = self.pipe._encode_prompt(
            source_prompt, self.device, 1, False, ""
        )
        target_embeds = self.pipe._encode_prompt(
            target_prompt, self.device, 1, False, ""
        )

        # Step 1: Extract features from source
        print("Extracting source features...")
        self.pipe.scheduler.set_timesteps(self.num_steps, device=self.device)
        t_mid = self.pipe.scheduler.timesteps[len(self.pipe.scheduler.timesteps) // 2]

        features_src = self.extract_features(init_latents, t_mid, source_embeds)

        # Step 2: Generate with target prompt
        print("Generating with token correspondence...")

        # Add noise
        noise = torch.randn_like(init_latents, generator=generator)
        strength = 0.7
        start_step = int(self.num_steps * (1 - strength))
        timesteps = self.pipe.scheduler.timesteps[start_step:]

        latent = self.pipe.scheduler.add_noise(init_latents, noise, timesteps[0])

        # Denoise with correspondence
        for i, t in enumerate(timesteps):
            # Extract current features
            features_tgt = self.extract_features(latent, t, target_embeds)

            # Compute correspondence every few steps
            if i % 5 == 0:
                correspondences = self.compute_correspondence(features_src, features_tgt)
            else:
                correspondences = []

            # Predict noise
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

            # Apply correspondence
            if correspondences:
                latent = self.apply_correspondence(latent_new, init_latents, correspondences)
            else:
                latent = latent_new

        # Decode
        latent = latent / self.pipe.vae.config.scaling_factor
        with torch.no_grad():
            image_output = self.pipe.vae.decode(latent).sample

        # Convert to PIL
        image_output = (image_output / 2 + 0.5).clamp(0, 1)
        image_output = image_output.cpu().permute(0, 2, 3, 1).numpy()[0]
        edited_image = Image.fromarray((image_output * 255).astype(np.uint8))

        return edited_image
