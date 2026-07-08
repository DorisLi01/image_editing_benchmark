"""
Real InstructPix2Pix model wrapper
Uses diffusers' official implementation
"""
import os
import torch
from PIL import Image
from diffusers import StableDiffusionInstructPix2PixPipeline, EulerAncestralDiscreteScheduler

from .base_model import BaseEditingModel


class InstructP2PModel(BaseEditingModel):
    def __init__(self, device: str = "cuda", **kwargs):
        """
        Initialize InstructPix2Pix model.

        Args:
            device: Device to run on
            **kwargs: Additional parameters
        """
        super().__init__(device, **kwargs)

    def setup(self, **kwargs):
        """
        Setup InstructPix2Pix pipeline using diffusers.
        """
        # Try local model first, then fallback to online
        local_model_path = '/home/lixiaotong/image_editing_benchmark/models/instruct-pix2pix-model'

        if os.path.exists(local_model_path):
            model_id = local_model_path
            print(f"Loading InstructPix2Pix from local: {model_id}")
        else:
            model_id = kwargs.get('model_id', 'timbrooks/instruct-pix2pix')
            print(f"Loading InstructPix2Pix from Hub: {model_id}")

        # Load InstructPix2Pix pipeline
        try:
            self.pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
                safety_checker=None
            )
        except Exception as e:
            print(f"Failed to load InstructPix2Pix model: {e}")
            print("Falling back to regular Stable Diffusion img2img...")
            # Fallback to regular img2img
            from diffusers import StableDiffusionImg2ImgPipeline
            sd_model = kwargs.get('sd_model', '/home/lixiaotong/MasaCtrl/models/stable-diffusion-v1-5')
            self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                sd_model,
                torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
                safety_checker=None
            )
            self.use_fallback = True
        else:
            self.use_fallback = False

        # Use EulerAncestralDiscrete scheduler as recommended
        self.pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
            self.pipe.scheduler.config
        )

        self.pipe = self.pipe.to(self.device)

        # Parameters
        self.num_steps = kwargs.get('num_steps', 50)
        self.guidance_scale = kwargs.get('guidance_scale', 7.5)
        self.image_guidance_scale = kwargs.get('image_guidance_scale', 1.5)

    def edit_image(
        self,
        image: Image.Image,
        source_prompt: str,
        target_prompt: str,
        **kwargs
    ) -> Image.Image:
        """
        Edit image using InstructPix2Pix.

        Args:
            image: Input PIL Image
            source_prompt: Description of source image (not used in InstructPix2Pix)
            target_prompt: Instruction for editing (e.g., "turn it into a golden retriever")
            **kwargs: Additional parameters

        Returns:
            Edited PIL Image
        """
        seed = kwargs.get('seed', 42)
        generator = torch.Generator(device=self.device).manual_seed(seed)

        # Preprocess image
        image = self.preprocess_image(image)

        if self.use_fallback:
            # Use img2img fallback
            print(f"InstructPix2Pix (fallback img2img): '{target_prompt}'")
            with torch.no_grad():
                output = self.pipe(
                    prompt=target_prompt,
                    image=image,
                    strength=0.7,
                    num_inference_steps=self.num_steps,
                    guidance_scale=self.guidance_scale,
                    generator=generator
                )
        else:
            # InstructPix2Pix uses instruction-based prompts
            # Convert "a golden retriever dog" to "turn it into a golden retriever"
            if not any(word in target_prompt.lower() for word in ['turn', 'make', 'change', 'convert', 'transform']):
                instruction = f"turn it into {target_prompt}"
            else:
                instruction = target_prompt

            print(f"InstructPix2Pix editing with instruction: '{instruction}'")

            # Generate edited image
            with torch.no_grad():
                output = self.pipe(
                    prompt=instruction,
                    image=image,
                    num_inference_steps=self.num_steps,
                    guidance_scale=self.guidance_scale,
                    image_guidance_scale=self.image_guidance_scale,
                    generator=generator
                )

        edited_image = output.images[0]

        return edited_image
