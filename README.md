# GenAI Video Platform

Production-grade, modular generative video AI system.

## Architecture
```
genai_video_platform/
├── api/                    # FastAPI application layer
│   ├── routers/            # Route handlers (inference, training, media)
│   ├── middleware/         # Auth, rate limiting, logging
│   └── schemas/            # Pydantic request/response models
├── core/                   # Cross-cutting concerns
│   ├── config.py           # Pydantic Settings (env-based)
│   ├── security.py         # JWT, OAuth2, secrets
│   └── exceptions.py       # Typed exception hierarchy
├── services/               # Business logic layer
│   ├── inference/          # Model serving orchestration
│   ├── training/           # Training job management
│   ├── media/              # FFmpeg/OpenCV pipeline
│   └── queue/              # Celery job queue
├── models/                 # ML model definitions
│   ├── architectures/      # DiT, U-Net, audio-video models
│   ├── adapters/           # LoRA, IC-LoRA, PEFT wrappers
│   └── registry/           # Model registry client
├── pipelines/              # ML pipeline stages
│   ├── data/               # Ingestion, preprocessing, DVC
│   ├── training/           # Distributed training loops
│   └── evaluation/         # FVD, SSIM, CLIP scoring
├── mlops/                  # MLOps tooling
│   ├── tracking/           # W&B + MLflow wrappers
│   ├── monitoring/         # Prometheus metrics, health checks
│   └── drift/              # Evidently drift detection
├── infrastructure/         # Deployment configs
│   ├── k8s/                # Kubernetes manifests
│   ├── terraform/          # GCP/AWS IaC
│   └── docker/             # Dockerfiles per service
└── tests/                  # Test pyramid
    ├── unit/
    ├── integration/
    └── e2e/
```

## Quick Start
```bash
cp .env.example .env
docker compose up -d
```

## Stack
- **Framework**: FastAPI + Uvicorn
- **ML**: PyTorch 2.x, HuggingFace Diffusers, PEFT
- **Serving**: NVIDIA Triton Inference Server, vLLM
- **Training**: DeepSpeed ZeRO, FSDP, Accelerate
- **MLOps**: W&B, MLflow, Evidently, Prometheus
- **Queue**: Celery + Redis
- **Storage**: GCS/S3, PostgreSQL, Redis, Qdrant
- **Infra**: GKE, Terraform, Docker, GitHub Actions
