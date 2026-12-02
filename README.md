
# ScotGen Pro

### Image generation architecture and machine learning research workspace

ScotGen Pro is an experimental image generation model and
standalone research platform developed to explore the architecture,
training, evaluation and inference of generative AI systems.

The project combines a custom multimodal diffusion transformer
implemented in PyTorch with a FastAPI backend and a React research
workspace.

Originally developed within Luvio Studio, ScotGen is being adapted
into an independent platform for machine learning experimentation
and architecture research.

## Research and workspace gallery

Screenshots documenting the ScotGen project and its research interfaces. The original engine is used within Luvio Studio; the standalone workspace is a separate integration under development.

![ScotGen project screenshot 1](docs/screenshots/Screenshot%202026-12-02%20173534.png)

![ScotGen project screenshot 2](docs/screenshots/Screenshot%202026-12-02%20173542.png)

![ScotGen project screenshot 3](docs/screenshots/Screenshot%202026-12-02%20173551.png)

![ScotGen project screenshot 4](docs/screenshots/Screenshot%202026-12-02%20173559.png)

![ScotGen project screenshot 5](docs/screenshots/Screenshot%202026-12-02%20173613.png)

![ScotGen project screenshot 6](docs/screenshots/Screenshot%202026-12-02%20173753.png)

![ScotGen project screenshot 7](docs/screenshots/Screenshot%202026-12-02%20173830.png)

## Project objectives

- Develop and investigate custom generative model architectures.
- Explore efficient training across different hardware configurations.
- Understand the relationship between architecture, training
  objectives, dataset composition and visual quality.
- Provide reproducible training and inference workflows.
- Document model development through quantitative measurements
  and visual research.

## Model architecture

ScotGen uses a hybrid Multimodal Diffusion Transformer (MMDiT)
architecture with dual-stream and single-stream transformer blocks.

The architecture incorporates:

- Rectified-flow training and sampling
- Multimodal attention
- Rotary positional embeddings (RoPE)
- Adaptive layer normalisation
- Qwen-based text conditioning
- KVAE latent image representation
- DINOv2 representation alignment (REPA)
- Multi-resolution training
- Classifier-free guidance
- Exponential moving average (EMA)
- Progressive model expansion

### Model configurations

| Configuration | ScotGen-S | ScotGen-L |
|---|---:|---:|
| Estimated parameters | 600M | 2.1B |
| Dual-stream blocks | 8 | 8 |
| Single-stream blocks | 20 | 24 |
| Total transformer blocks | 28 | 32 |

Model configurations are defined independently in YAML, allowing
architectural parameters to be modified without rewriting the
training infrastructure.

Parameter counts are approximate.

## Architecture overview

```text
Text prompt -> Qwen text encoder --------------------+
                                                     v
Training image -> KVAE encoder -> Latents -> Flow matching
                                                     |
                                                     v
                                      Dual-stream transformer blocks
                                                     |
                                      Single-stream transformer blocks
                                          |                     |
                                          v                     v
                                  Velocity prediction    REPA alignment
                                          |                     ^
                                          |              DINOv2 features
                                          v                     |
                                      Training objective <-----+
                                          |
                                     AdamW optimiser
                                          |
                                     Model checkpoints
```

## Research workspace

The standalone application provides five integrated workspaces.

### Overview

- Model configuration inspection
- Architecture visualisation
- Parameter estimates
- Training performance monitoring
- Recent visual research samples

### Dataset management

- Source image and caption inspection
- Filename-based caption pairing
- Missing caption identification
- Prepared dataset discovery
- Dataset manifest inspection

The underlying training engine supports prepared latent datasets,
text embeddings, representation alignment features and
multi-resolution image views.

### Training

- Configurable training sessions
- CUDA and CPU device configuration
- GPU and CPU-offloaded AdamW
- Gradient accumulation
- Mixed-precision configuration
- Training subprocess management
- Live flow and validation loss visualisation
- Training logs
- Checkpoint recovery
- Persistent training session history

### Training diary

A persistent visual research archive for documenting model
development across checkpoints.

- Generated image storage
- Checkpoint and model identification
- Generation prompt recording
- Resolution inspection
- Chronological comparison
- Model-specific filtering

### Inference

A dedicated text-to-image experimentation workspace connected
to the original ScotGen sampling functions.

- Checkpoint selection
- EMA weight loading
- Configurable image dimensions
- Sampling step configuration
- Classifier-free guidance
- Reproducible seeded generation
- Generation history
- Image export
- Training diary integration

## Inference pipeline

```text
Prompt -> Qwen encoder ----+
                           |
Seed -> Initial noise -----+--> ScotGen transformer
                           |          |
Trained checkpoint --------+          v
                              Rectified-flow sampling
                                      |
                              Latent denormalisation
                                      |
                                 KVAE decoder
                                      |
                                Generated image
```

## Engineering approach

### Hardware-aware training

The training engine separates model architecture from hardware
configuration.

Training profiles control optimiser placement, precision,
gradient checkpointing, attention chunking and other memory
management settings.

This allows the same architecture to be investigated across
different compute environments.

### Checkpoint portability

The training engine supports checkpoint recovery and moving
training between supported optimiser configurations.

Checkpoints preserve model weights, optimiser state, EMA weights,
training state and architecture information.

### Representation alignment

ScotGen incorporates DINOv2 features into its training objective
through representation alignment.

This provides an additional learning signal alongside the
generative flow-matching objective.

### Research observability

Training measurements and generated samples provide complementary
ways of evaluating model development.

The workspace separates quantitative training measurements from
visual research, allowing both to be investigated independently.

## Application architecture

```text
React / TypeScript workspace
            |
       FastAPI REST API
            |
            +-- Training service -> Training worker --+
            |                                         |
            +-- Inference service --------------------+--> ScotGen PyTorch engine
            |                                         |      |-- Model checkpoints
            |                                         |      +-- Training metrics
            |                                         +--> Generated images
            |
            +-- Training diary service -> Research sample storage
```

## Technology stack

| Layer | Technology |
|---|---|
| Model architecture | PyTorch |
| Machine learning | Transformers, NumPy |
| Backend | Python, FastAPI |
| Frontend | React, TypeScript |
| Build tooling | Vite |
| Configuration | YAML, JSON |
| Training metrics | JSONL |
| Persistence | Filesystem |
| Image processing | Pillow |
| GPU acceleration | CUDA |

## Repository structure

```text
scotgenpro/
├── backend/
│   ├── scotgen/
│   │   ├── model.py
│   │   ├── train.py
│   │   ├── data.py
│   │   ├── sample.py
│   │   ├── prepare.py
│   │   ├── geometry.py
│   │   ├── grow.py
│   │   └── codec_test.py
│   ├── configs/
│   │   └── models/
│   ├── main.py
│   ├── training_service.py
│   ├── training_worker.py
│   ├── inference_service.py
│   ├── diary_service.py
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── Training.tsx
│   │   ├── Inference.tsx
│   │   ├── Diary.tsx
│   │   ├── LossChart.tsx
│   │   └── api.ts
│   └── package.json
├── storage/
│   ├── datasets/
│   ├── checkpoints/
│   ├── samples/
│   └── logs/
└── README.md
```

## Getting started

### Prerequisites

- Python 3.10 or newer
- Node.js and npm
- Git
- A compatible CUDA environment for GPU execution

A GPU is not required to launch and inspect the research workspace.

### Clone the repository

```bash
git clone https://github.com/joeelliott87uk/scotgenpro.git
cd scotgenpro
```

### Backend setup

```bash
cd backend
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install dependencies and start the API:

```bash
pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Backend:

http://localhost:8000

Interactive API documentation:

http://localhost:8000/docs

### Frontend setup

Open a second terminal from the repository root:

```bash
cd frontend
npm install
npm run dev
```

Research workspace:

http://localhost:5173

### Production frontend build

```bash
npm run build
```

## Training and inference execution

Training and inference execution are disabled by default.

This allows the research workspace to run independently of
expensive compute infrastructure.

Execution can be enabled on an appropriately configured host
using the following environment variables:

```text
SCOTGEN_ENABLE_TRAINING=1
SCOTGEN_ENABLE_INFERENCE=1
```

Training requires compatible prepared datasets.

Inference requires trained checkpoints, the compatible text
encoder, KVAE implementation and model dependencies.

Place compatible checkpoints inside:

```text
storage/checkpoints/
```

Model weights and training datasets are not distributed as part
of this repository.

## Project status

ScotGen's original model and training engine have been developed
and used within Luvio Studio's research environment.

The standalone ScotGen Pro application is an active development
project adapting that engine into an independent research workspace.

### Implemented

- [x] Custom MMDiT architecture
- [x] Configurable model sizes
- [x] Rectified-flow training engine
- [x] Hardware-aware optimiser configurations
- [x] Checkpoint management
- [x] Standalone FastAPI application
- [x] React research workspace
- [x] Training controller integration
- [x] Live training metric visualisation
- [x] Persistent training diary
- [x] Standalone inference adapter
- [x] Successful frontend production build

### In development

- [ ] Standalone end-to-end GPU validation
- [ ] Automated integration testing
- [ ] Graceful training interruption
- [ ] Persistent training process recovery
- [ ] Standalone dataset preparation pipeline
- [ ] Automatic checkpoint sample generation
- [ ] Persistent inference experiment history
- [ ] Multi-model architecture registration
- [ ] Architecture experimentation workspace

## Future direction

### Model Training Centre

ScotGen Pro represents the foundation of a broader machine
learning research platform.

The long-term objective is to separate shared research
infrastructure from individual model implementations, allowing
multiple architectures and generative modalities to be
investigated within the same environment.

Planned capabilities include:

- Custom architecture registration
- Configurable transformer architectures
- Architecture comparison experiments
- Model and dataset versioning
- Distributed training orchestration
- Experiment tracking
- Reproducible evaluation benchmarks
- Image, video, language and audio model research

ScotGen will serve as the first architecture within this
expanded research environment.

## Author

**Joe Elliott**

AI engineering, generative model research and software development.

Founder of Luvio Studio.

This project forms part of my ongoing research into machine
learning architecture, intelligent systems and the engineering
infrastructure required to develop them.

- GitHub: https://github.com/joeelliott87uk
- Luvio Studio: https://luviostudios.com

## Licence

See the LICENSE file for repository licensing terms.

Third-party models and dependencies remain subject to their
respective licences.
