"""
Real Plug-and-Play (PnP) model wrapper
Implements attention injection for structure-preserving editing
"""
import sys
import os
sys.path.append('/home/lixiaotong/image_editing_benchmark/external_methods/plug-and-play')

import torch
from PIL import Image
import numpy as np
from diffusers import StableDiffusionImg2ImgPipeline, DDIMScheduler, DDIMInverseScheduler
from typing import Optional, List

from .base_model import BaseEditingModel


class AttentionStore:
    """Store attention maps during diffusion process"""
    def __init__(self):
        self.step_store = {}
        self.attention_store = []

    def __call__(self, attn, is_cross: bool, place_in_unet: str):
        if is_cross:
            key = f"{place_in_unet}"
            if key not in self.step_store:
                self.step_store[key] = []
            self.step_store[key].append(attn)
        return attn

    def between_steps(self):
        self.attention_store.append(self.step_store)
        self.step_store = {}


def register_attention_control(model, controller):
    """Register attention control hooks"""
    def ca_forward(self, place_in_unet):
        def forward(x, encoder_hidden_states=None, attention_mask=None):
            batch_size, sequence_length, dim = x.shape
            h = self.heads

            q = self.to_q(x)
            is_cross = encoder_hidden_states is not None
            encoder_hidden_states = encoder_hidden_states if is_cross else x
            k = self.to_k(encoder_hidden_states)
            v = self.to_v(encoder_hidden_states)

            q = self.reshape_heads_to_batch_dim(q)
            k = self.reshape_heads_to_batch_dim(k)
            v = self.reshape_heads_to_batch_dim(v)

            sim = torch.einsum("b i d, b j d -> b i j", q, k) * self.scale

            attn = sim.softmax(dim=-1)

            # Store or inject attention
            attn = controller(attn, is_cross, place_in_unet)

            out = torch.einsum("b i j, b j d -> b i d", attn, v)
            out = self.reshape_batch_dim_to_heads(out)

            return self.to_out(out)

        return forward

    # Register hooks for all attention layers
    for name, module in model.unet.named_modules():
        if type(module).__name__ == "CrossAttention":
            module.forward = ca_forward(module, name)

    return controller


class PnPModel(BaseEditingModel):
    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device, **kwargs)

    def setup(self, **kwargs):
        """
        Setup Plug-and-Play pipeline.
        """
        model_id = kwargs.get('model_id', '/home/lixiaotong/MasaCtrl/models/stable-diffusion-v1-5')

        print(f"Loading PnP from {model_id}")

        # Load Stable Diffusion Img2Img pipeline
        self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
            safety_checker=None
        ).to(self.device)

        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)

        # Create inverse scheduler for DDIM inversion
        self.inverse_scheduler = DDIMInverseScheduler.from_config(self.pipe.scheduler.config)

        # Parameters
        self.num_steps = kwargs.get('num_steps', 50)
        self.guidance_scale = kwargs.get('guidance_scale', 7.5)

        # PnP specific: which steps to inject attention
        self.injection_steps = kwargs.get('injection_steps', list(range(0, 30)))

    def ddim_inversion(self, image, source_prompt):
        """
        Perform DDIM inversion to get initial latent.
        """
        # Convert image to tensor
        if isinstance(image, Image.Image):
            image = np.array(image)

        image = torch.from_numpy(image).float() / 127.5 - 1.0
        image = image.permute(2, 0, 1).unsqueeze(0).to(self.device)

        # Encode image to latent
        latents = self.pipe.vae.encode(image.to(self.pipe.vae.dtype)).latent_dist.sample()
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

        # DDIM inversion loop
        self.inverse_scheduler.set_timesteps(self.num_steps, device=self.device)

        latent = latents
        for t in self.inverse_scheduler.timesteps:
            latent_model_input = self.inverse_scheduler.scale_model_input(latent, t)
            noise_pred = self.pipe.unet(
                latent_model_input,
                t,
                encoder_hidden_states=text_embeddings
            ).sample

            latent = self.inverse_scheduler.step(noise_pred, t, latent).prev_sample

        return latent

    def edit_image(
        self,
        image: Image.Image,
        source_prompt: str,
        target_prompt: str,
        **kwargs
    ) -> Image.Image:
        """
        Edit image using Plug-and-Play with attention injection.
        """
        seed = kwargs.get('seed', 42)
        generator = torch.Generator(device=self.device).manual_seed(seed)

        print(f"PnP editing: '{source_prompt}' -> '{target_prompt}'")

        # Preprocess image
        image = self.preprocess_image(image)

        # Step 1: DDIM Inversion with source prompt, store attention
        print("Step 1: DDIM inversion and storing attention...")
        attention_store = AttentionStore()
        register_attention_control(self.pipe, attention_store)

        inverted_latent = self.ddim_inversion(image, source_prompt)

        stored_attentions = attention_store.attention_store

        # Step 2: Denoise with target prompt, inject stored attention
        print("Step 2: Generating with attention injection...")

        # Create attention injection controller
        class AttentionInject:
            def __init__(self, stored_attentions, injection_steps):
                self.stored_attentions = stored_attentions
                self.injection_steps = injection_steps
                self.current_step = 0

            def __call__(self, attn, is_cross, place_in_unet):
                # Inject attention from source in specified steps
                if self.current_step in self.injection_steps and is_cross:
                    if self.current_step < len(self.stored_attentions):
                        key = place_in_unet
                        if key in self.stored_attentions[self.current_step]:
                            stored_attn = self.stored_attentions[self.current_step][key][0]
                            # Inject stored attention
                            return stored_attn
                return attn

            def between_steps(self):
                self.current_step += 1

        injector = AttentionInject(stored_attentions, self.injection_steps)
        register_attention_control(self.pipe, injector)

        # Get target text embeddings
        text_inputs = self.pipe.tokenizer(
            target_prompt,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        target_embeddings = self.pipe.text_encoder(text_inputs.input_ids.to(self.device))[0]

        # Denoise with target prompt
        self.pipe.scheduler.set_timesteps(self.num_steps, device=self.device)
        latent = inverted_latent

        for t in self.pipe.scheduler.timesteps:
            latent_model_input = self.pipe.scheduler.scale_model_input(latent, t)

            noise_pred = self.pipe.unet(
                latent_model_input,
                t,
                encoder_hidden_states=target_embeddings
            ).sample

            latent = self.pipe.scheduler.step(
                noise_pred, t, latent, generator=generator
            ).prev_sample

            injector.between_steps()

        # Decode latent to image
        latent = latent / self.pipe.vae.config.scaling_factor
        with torch.no_grad():
            image_output = self.pipe.vae.decode(latent).sample

        # Convert to PIL
        image_output = (image_output / 2 + 0.5).clamp(0, 1)
        image_output = image_output.cpu().permute(0, 2, 3, 1).numpy()[0]
        edited_image = Image.fromarray((image_output * 255).astype(np.uint8))

        return edited_image
