# Image Editing Models

This document provides detailed information about each image editing model in the benchmark.

## Quick Comparison Table

| Model | Year | LPIPS ↓ | SSIM ↑ | CLIP ↑ | Time (s) | Strengths |
|-------|------|---------|--------|--------|----------|-----------|
| InstructP2P | 2023 | 0.2-0.4 | 0.5-0.7 | 0.25-0.35 | 30-50 | Fast, instruction-following |
| Imagic | 2023 | 0.25-0.45 | 0.5-0.7 | 0.25-0.35 | 150-250 | High quality |
| PnP | 2023 | 0.25-0.45 | 0.5-0.7 | 0.2-0.3 | 80-120 | Structure preservation |
| MasaCtrl | 2023 | 0.3-0.5 | 0.5-0.7 | 0.2-0.3 | 100-150 | Consistent editing |
| MasaFusion | 2023 | 0.3-0.5 | 0.4-0.6 | 0.2-0.3 | 100-150 | Attention fusion |
| NTI | 2023 | 0.3-0.5 | 0.45-0.65 | 0.2-0.3 | 100-150 | Accurate inversion |
| EDICT | 2022 | 0.3-0.5 | 0.5-0.7 | 0.2-0.3 | 120-180 | Exact inversion |
| DiffEdit | 2023 | 0.3-0.5 | 0.4-0.6 | 0.2-0.3 | 80-120 | Auto masking |

## Detailed Model Information

### 1. **InstructP2P** (InstructPix2Pix)
- **Paper:** InstructPix2Pix: Learning to Follow Image Editing Instructions
- **Year:** 2023
- **Best for:** Natural language instructions, fast inference
- **Key idea:** Trained on instruction-following dataset

### 2. **Imagic** 
- **Paper:** Imagic: Text-Based Real Image Editing with Diffusion Models
- **Year:** 2023 (CVPR)
- **Best for:** High-quality complex edits
- **Key idea:** Optimizes text embeddings to match source image

### 3. **PnP** (Plug-and-Play)
- **Paper:** Plug-and-Play Diffusion Features for Text-Driven Image-to-Image Translation
- **Year:** 2023
- **Best for:** Structure preservation
- **Key idea:** Injects source attention during generation

### 4. **MasaCtrl**
- **Paper:** MasaCtrl: Tuning-Free Mutual Self-Attention Control
- **Year:** 2023
- **Best for:** Consistent synthesis
- **Key idea:** Controls mutual self-attention between source and target

### 5-14. **Other Models**
See full documentation in the paper references.

## Metric Ranges (Expected)

- **LPIPS:** 0.2-0.5 (lower = better background preservation)
- **SSIM:** 0.4-0.7 (higher = better structure preservation)  
- **CLIP Directional Sim:** 0.15-0.35 (higher = better edit alignment)
- **Inference Time:** 30-250s per image

## Usage Recommendations

**For speed:** Use InstructP2P or Blended Diffusion  
**For quality:** Use Imagic or PnP  
**For structure:** Use PnP or EDICT  
**Balanced:** InstructP2P or MasaCtrl
