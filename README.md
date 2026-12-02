# ScotGen

ScotGen is an experimental image generation model built around a multimodal diffusion transformer (MMDiT) architecture.

## Why I started this project

ScotGen started out of frustration with commercial image generation models. I wanted more control over the images I was generating, without constantly spending credits trying to get a model to produce what I had in mind.

Rather than fine-tuning an existing diffusion model, I wanted to explore building my own architecture, understanding the training process and seeing how a model learns to generate images from noise.

What started as an experiment has become an ongoing research project covering model architecture, dataset preparation, training optimisation and image generation.

## Architecture

ScotGen uses a hybrid multimodal diffusion transformer architecture, combining dual-stream and single-stream transformer blocks.

The architecture includes:

- Dual-stream processing of image and text tokens with joint attention.
- Single-stream transformer blocks for combined token processing.
- Rotary positional embeddings (RoPE).
- Flow matching with resolution-dependent timestep shifting.
- Adaptive layer normalisation.
- Frozen KVAE latent encoding and decoding.
- Qwen-based text conditioning.
- DINOv2 representation alignment (REPA).
- Progressive model expansion.

The architecture is designed with high-resolution image generation in mind, with the longer-term ambition of providing a spatial foundation for video generation.

## Training

The training pipeline has been designed to support different hardware configurations without requiring separate implementations for each GPU.

Key features include:

- GPU and CPU-offloaded AdamW optimisation.
- Gradient accumulation and checkpointing.
- Exponential moving averages (EMA).
- Mixed-precision training.
- Multi-resolution image training.
- Checkpoint saving and recovery.
- Training metrics and validation.
- Consistent sampling throughout training to evaluate visual progress.

One area I have been particularly interested in is progressive model expansion: increasing the capacity of an existing model by introducing additional transformer blocks whilst preserving its previously learned weights and initial behaviour.

## Dataset preparation

The preparation pipeline converts images into the representations required for training.

This includes:

1. Image captioning.
2. Text encoding.
3. Image latent encoding.
4. DINOv2 feature extraction.
5. Multi-resolution dataset preparation.

Training uses a combination of whole images and higher-resolution crops, allowing the model to learn both overall composition and finer visual details.

## Training progress

The early stages of training were not particularly glamorous. Initial outputs consisted of noise, followed by what looked remarkably like barcodes.

The model has since progressed to generating recognisable landscapes, demonstrating composition, colour, lighting and depth.

Current outputs have a more painterly appearance than the photorealistic results I am ultimately working towards.

The project remains experimental, and there is still a considerable amount to learn.

## Testing

The model suite includes a miniature architecture configuration for testing without requiring expensive GPU infrastructure.

Existing test entry points include:

```bash
python -m scotgen.model --quick --device cpu
python -m scotgen.train --self-test
python -m scotgen.data --self-test
python -m scotgen.sample --self-test
python -m scotgen.grow --self-test
```

## Technology

- Python
- PyTorch
- Hugging Face Transformers
- NumPy
- Pillow
- CUDA
- YAML

## Research objectives

- Improve photorealistic image generation.
- Improve facial anatomy and identity consistency.
- Explore efficient high-resolution training.
- Evaluate the impact of dataset quality and composition.
- Investigate progressive model scaling.
- Explore the transition from image generation to video generation.

## About this repository

This repository contains a research-focused extraction of ScotGen from a larger AI-powered creative production platform.

The project has been developed through independent research, experimentation and AI-assisted software development.

I intend to use this repository to document the architecture, experiments, technical decisions and ongoing development of the model.

## Project status

Active research and development.

ScotGen is not currently intended to be a production-ready image generation model. Trained model weights and production datasets are not included in this repository.

## Author

Joe Elliott

Independent AI and software engineering research.

## Licence

Copyright © 2026 Joe Elliott. All rights reserved.

Third-party components remain subject to their respective licences.
