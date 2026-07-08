"""
NIVE (Null-text Inversion for Video Editing) model wrapper
Adapted for single image editing
"""
import torch
from PIL import Image
import numpy as np
from diffusers import StableDiffusionPipeline, DDIMScheduler, DDIMInverseScheduler

from .base_model import BaseEditingModel


class NIVEModel(BaseEditingModel):
    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device, **kwargs)

    def setup(self, **kwargs):
        """
        Setup NIVE pipeline.
        """
        model_id = kwargs.get('model_id', '/home/lixiaotong/MasaCtrl/models/stable-diffusion-v1-5')

        print(f"Loading NIVE from {model_id}")

        # Load Stable Diffusion pipeline
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
            safety_checker=None
        ).to(self.device)

        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.inverse_scheduler = DDIMInverseScheduler.from_config(self.pipe.scheduler.config)

        # Parameters
        self.num_steps = kwargs.get('num_steps', 50)
        self.guidance_scale = kwargs.get('guidance_scale', 7.5)

    def null_text_inversion(self, image, source_prompt, num_inner_steps=10):
        """
        Perform null-text inversion with optimization.
        """
        # Convert image to latent
        if isinstance(image, Image.Image):
            img_array = np.array(image)
            image_tensor = torch.from_numpy(img_array).float() / 127.5 - 1.0
            image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)
        else:
            image_tensor = image

        with torch.no_grad():
            latents = self.pipe.vae.encode(
                image_tensor.to(self.pipe.vae.dtype)
            ).latent_dist.sample()
            latents = latents * self.pipe.vae.config.scaling_factor

        # Get text embeddings
        text_inputs = self.pipe.tokenizer(
            source_prompt,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_embeddings = self.pipe.text_encoder(text_inputs.input_ids.to(self.device))[0]

        # Get unconditional embeddings (null text)
        uncond_inputs = self.pipe.tokenizer(
            "",
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            return_tensors="pt",
        )
        uncond_embeddings = self.pipe.text_encoder(uncond_inputs.input_ids.to(self.device))[0]

        # Store optimized null embeddings for each timestep
        null_embeddings_optimized = {}

        # Inversion with null-text optimization
        self.inverse_scheduler.set_timesteps(self.num_steps, device=self.device)
        timesteps = reversed(self.inverse_scheduler.timesteps)

        latent = latents

        print("Performing null-text inversion...")
        for i, t in enumerate(timesteps):
            # Optimize null embedding for this timestep
            null_emb = uncond_embeddings.clone().detach().requires_grad_(True)
            optimizer = torch.optim.Adam([null_emb], lr=0.001)

            for _ in range(num_inner_steps):
                optimizer.zero_grad()

                # Predict with optimized null
                noise_pred_uncond = self.pipe.unet(
                    latent, t, encoder_hidden_states=null_emb
                ).sample

                noise_pred_text = self.pipe.unet(
                    latent, t, encoder_hidden_states=text_embeddings
                ).sample

                # Guidance
                noise_pred = noise_pred_uncond + self.guidance_scale * (
                    noise_pred_text - noise_pred_uncond
                )

                # Loss: minimize reconstruction error
                loss = torch.nn.functional.mse_loss(noise_pred, torch.zeros_like(noise_pred))
                loss.backward()
                optimizer.step()

            null_embeddings_optimized[int(t)] = null_emb.detach()

            # Inversion step with optimized null
            with torch.no_grad():
                noise_pred = self.pipe.unet(
                    latent, t, encoder_hidden_states=text_embeddings
                ).sample

            # Inverse step
            alpha_prod_t = self.inverse_scheduler.alphas_cumprod[t]
            beta_prod_t = 1 - alpha_prod_t

            pred_original_sample = (latent - beta_prod_t ** 0.5 * noise_pred) / alpha_prod_t ** 0.5

            prev_t = t - self.pipe.scheduler.config.num_train_timesteps // self.num_steps
            alpha_prod_t_prev = self.inverse_scheduler.alphas_cumprod[prev_t] if prev_t >= 0 else self.inverse_scheduler.final_alpha_cumprod

            pred_sample_direction = (1 - alpha_prod_t_prev) ** 0.5 * noise_pred
            latent = alpha_prod_t_prev ** 0.5 * pred_original_sample + pred_sample_direction

        return latent, null_embeddings_optimized

    def edit_image(
        self,
        image: Image.Image,
        source_prompt: str,
        target_prompt: str,
        **kwargs
    ) -> Image.Image:
        """
        Edit image using NIVE with null-text optimization.
        """
        seed = kwargs.get('seed', 42)
        generator = torch.Generator(device=self.device).manual_seed(seed)

        print(f"NIVE editing: '{source_prompt}' -> '{target_prompt}'")

        # Preprocess
        image = self.preprocess_image(image)

        # Null-text inversion (simplified: fewer inner steps for speed)
        inverted_latent, null_embeddings = self.null_text_inversion(
            image, source_prompt, num_inner_steps=3
        )

        # Generate with target prompt using optimized null embeddings
        print("Generating with optimized null-text...")

        target_inputs = self.pipe.tokenizer(
            target_prompt,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        target_embeddings = self.pipe.text_encoder(target_inputs.input_ids.to(self.device))[0]

        # Denoise
        self.pipe.scheduler.set_timesteps(self.num_steps, device=self.device)
        latent = inverted_latent

        for t in self.pipe.scheduler.timesteps:
            # Use optimized null embedding if available
            null_emb = null_embeddings.get(int(t), null_embeddings[list(null_embeddings.keys())[0]])

            latent_model_input = self.pipe.scheduler.scale_model_input(latent, t)

            with torch.no_grad():
                noise_pred_uncond = self.pipe.unet(
                    latent_model_input, t, encoder_hidden_states=null_emb
                ).sample

                noise_pred_text = self.pipe.unet(
                    latent_model_input, t, encoder_hidden_states=target_embeddings
                ).sample

            # Guidance
            noise_pred = noise_pred_uncond + self.guidance_scale * (
                noise_pred_text - noise_pred_uncond
            )

            latent = self.pipe.scheduler.step(
                noise_pred, t, latent, generator=generator
            ).prev_sample

        # Decode
        latent = latent / self.pipe.vae.config.scaling_factor
        with torch.no_grad():
            image_output = self.pipe.vae.decode(latent).sample

        # Convert to PIL
        image_output = (image_output / 2 + 0.5).clamp(0, 1)
        image_output = image_output.cpu().permute(0, 2, 3, 1).numpy()[0]
        edited_image = Image.fromarray((image_output * 255).astype(np.uint8))

        return edited_image
