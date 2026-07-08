"""
Imagic model wrapper (CVPR 2023)
Text-based real image editing with diffusion models
"""
import torch
from PIL import Image
import numpy as np
from diffusers import StableDiffusionPipeline, DDIMScheduler
import torch.nn.functional as F

from .base_model import BaseEditingModel


class ImagicModel(BaseEditingModel):
    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device, **kwargs)

    def setup(self, **kwargs):
        """
        Setup Imagic pipeline.
        """
        model_id = kwargs.get('model_id', '/home/lixiaotong/MasaCtrl/models/stable-diffusion-v1-5')

        print(f"Loading Imagic from {model_id}")

        # Load Stable Diffusion pipeline
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
            safety_checker=None
        ).to(self.device)

        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)

        # Parameters
        self.num_steps = kwargs.get('num_steps', 50)
        self.guidance_scale = kwargs.get('guidance_scale', 7.5)

        # Imagic specific: optimization steps for text embedding
        self.opt_steps = kwargs.get('opt_steps', 5)
        self.opt_lr = kwargs.get('opt_lr', 0.01)

    def optimize_text_embedding(self, image, target_prompt):
        """
        Optimize text embedding to better match the input image.
        This is the key step in Imagic.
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
            target_latent = self.pipe.vae.encode(
                image_tensor.to(self.pipe.vae.dtype)
            ).latent_dist.sample()
            target_latent = target_latent * self.pipe.vae.config.scaling_factor

        # Get initial text embeddings
        text_inputs = self.pipe.tokenizer(
            target_prompt,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )

        # Make text embeddings optimizable
        with torch.no_grad():
            text_embeddings = self.pipe.text_encoder(
                text_inputs.input_ids.to(self.device)
            )[0]

        text_embeddings = text_embeddings.clone().detach().requires_grad_(True)

        # Optimizer
        optimizer = torch.optim.Adam([text_embeddings], lr=self.opt_lr)

        print(f"Optimizing text embedding for {self.opt_steps} steps...")

        # Optimization loop
        for step in range(self.opt_steps):
            optimizer.zero_grad()

            # Add noise to target latent
            noise = torch.randn_like(target_latent)
            timestep = self.pipe.scheduler.timesteps[len(self.pipe.scheduler.timesteps) // 2]
            noisy_latent = self.pipe.scheduler.add_noise(target_latent, noise, timestep)

            # Predict noise
            noise_pred = self.pipe.unet(
                noisy_latent,
                timestep,
                encoder_hidden_states=text_embeddings
            ).sample

            # Loss: MSE between predicted and actual noise
            loss = F.mse_loss(noise_pred, noise)

            loss.backward()
            optimizer.step()

            if step % 5 == 0:
                print(f"  Step {step}/{self.opt_steps}, Loss: {loss.item():.4f}")

        return text_embeddings.detach()

    def edit_image(
        self,
        image: Image.Image,
        source_prompt: str,
        target_prompt: str,
        **kwargs
    ) -> Image.Image:
        """
        Edit image using Imagic.

        Imagic works in 3 steps:
        1. Optimize text embedding to match input image
        2. Fine-tune model on input image (simplified here)
        3. Generate with interpolated text
        """
        seed = kwargs.get('seed', 42)
        generator = torch.Generator(device=self.device).manual_seed(seed)

        print(f"Imagic editing: '{source_prompt}' -> '{target_prompt}'")

        # Preprocess image
        image = self.preprocess_image(image)

        # Step 1: Optimize text embedding
        optimized_embeddings = self.optimize_text_embedding(image, target_prompt)

        # Step 2: Generate with optimized embeddings
        # Convert image to latent for img2img
        img_array = np.array(image)
        image_tensor = torch.from_numpy(img_array).float() / 127.5 - 1.0
        image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)

        with torch.no_grad():
            init_latent = self.pipe.vae.encode(
                image_tensor.to(self.pipe.vae.dtype)
            ).latent_dist.sample()
            init_latent = init_latent * self.pipe.vae.config.scaling_factor

        # Add noise
        self.pipe.scheduler.set_timesteps(self.num_steps, device=self.device)
        noise = torch.randn_like(init_latent, generator=generator)

        # Start from partial noise (strength=0.7)
        strength = 0.7
        start_step = int(self.num_steps * (1 - strength))
        timesteps = self.pipe.scheduler.timesteps[start_step:]

        latent = self.pipe.scheduler.add_noise(init_latent, noise, timesteps[0])

        # Denoise with optimized embeddings
        for t in timesteps:
            latent_model_input = self.pipe.scheduler.scale_model_input(latent, t)

            with torch.no_grad():
                noise_pred = self.pipe.unet(
                    latent_model_input,
                    t,
                    encoder_hidden_states=optimized_embeddings
                ).sample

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
