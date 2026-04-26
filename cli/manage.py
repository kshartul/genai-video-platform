#!/usr/bin/env python3
"""
cli/manage.py — Platform management CLI.

Usage:
  python -m cli.manage models download --model-id stabilityai/stable-video-diffusion-img2vid-xt
  python -m cli.manage models register --run-id abc123 --name character-alice
  python -m cli.manage models promote --name character-alice --version 3 --stage production
  python -m cli.manage train lora --config configs/lora_alice.yaml
  python -m cli.manage eval run --job-id abc123
  python -m cli.manage data validate --dataset-path gs://bucket/dataset
  python -m cli.manage db migrate
  python -m cli.manage ab create --config configs/ab_cfg_scale.yaml
  python -m cli.manage ab results --name cfg-scale-test
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import click
import yaml
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

console = Console()
logging.basicConfig(level=logging.WARNING)


# ── CLI groups ─────────────────────────────────────────────────────────────────

@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose output")
def cli(verbose: bool):
    """GenAI Video Platform management CLI."""
    if verbose:
        logging.basicConfig(level=logging.DEBUG)


@cli.group()
def models():
    """Model registry and download operations."""

@cli.group()
def train():
    """Training pipeline operations."""

@cli.group()
def eval():
    """Evaluation operations."""

@cli.group()
def data():
    """Dataset validation and preprocessing."""

@cli.group()
def db():
    """Database migration operations."""

@cli.group()
def ab():
    """A/B experiment management."""

@cli.group()
def jobs():
    """Job queue operations."""


# ── Model commands ─────────────────────────────────────────────────────────────

@models.command()
@click.option("--model-id", required=True, help="HuggingFace model ID")
@click.option("--revision", default="main", help="Git revision/tag")
@click.option("--local-dir", default=None, help="Override cache directory")
def download(model_id: str, revision: str, local_dir: Optional[str]):
    """Download a model from HuggingFace Hub to local cache."""
    from models.registry.registry_client import get_registry_client
    console.print(f"[bold blue]Downloading[/bold blue] {model_id} @ {revision}")
    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}")) as p:
        task = p.add_task("Downloading...", total=None)
        try:
            client = get_registry_client()
            path = client.download_base_model(model_id, revision=revision, local_dir=local_dir)
            p.update(task, description="[green]Complete")
        except Exception as exc:
            console.print(f"[red]Download failed:[/red] {exc}")
            sys.exit(1)
    console.print(f"[green]Saved to:[/green] {path}")


@models.command()
@click.option("--run-id", required=True, help="MLflow run ID")
@click.option("--name", required=True, help="Registry model name")
@click.option("--artifact-path", default="lora_adapter")
def register(run_id: str, name: str, artifact_path: str):
    """Register a trained LoRA adapter in the model registry."""
    from models.registry.registry_client import get_registry_client
    client = get_registry_client()
    with console.status(f"Registering [bold]{name}[/bold] from run {run_id}..."):
        version = client.register_adapter(run_id, name, artifact_path)
    if version:
        console.print(f"[green]Registered:[/green] {name} v{version.version}")
    else:
        console.print("[red]Registration failed — check MLflow tracking server[/red]")
        sys.exit(1)


@models.command()
@click.option("--name", required=True)
@click.option("--version", required=True)
@click.option("--stage", type=click.Choice(["staging", "production", "archived"]), required=True)
def promote(name: str, version: str, stage: str):
    """Promote a model version to a new stage."""
    from models.registry.registry_client import get_registry_client, ModelStage
    client = get_registry_client()
    stage_enum = ModelStage(stage.capitalize())
    with console.status(f"Promoting {name} v{version} → {stage}..."):
        if stage_enum == ModelStage.PRODUCTION:
            success = client.promote_to_production(name, version)
        elif stage_enum == ModelStage.STAGING:
            success = client.promote_to_staging(name, version)
        else:
            success = client._transition_stage(name, version, stage_enum)

    if success:
        console.print(f"[green]Promoted:[/green] {name} v{version} → {stage}")
    else:
        console.print("[red]Promotion failed[/red]")
        sys.exit(1)


@models.command(name="list")
@click.option("--name", required=True, help="Registry model name")
def list_versions(name: str):
    """List all versions of a registered model."""
    from models.registry.registry_client import get_registry_client
    client = get_registry_client()
    versions = client.list_versions(name)
    if not versions:
        console.print(f"[yellow]No versions found for[/yellow] {name}")
        return
    table = Table(title=f"Model: {name}")
    table.add_column("Version", style="cyan")
    table.add_column("Stage", style="bold")
    table.add_column("Run ID")
    table.add_column("URI")
    for v in versions:
        colour = {"Production": "green", "Staging": "yellow", "Archived": "dim"}.get(v.stage.value, "white")
        table.add_row(v.version, f"[{colour}]{v.stage.value}[/{colour}]", v.run_id[:8], v.artifact_uri[:50])
    console.print(table)


@models.command()
@click.option("--name", required=True)
def rollback(name: str):
    """Rollback production model to previous staging version."""
    from models.registry.registry_client import get_registry_client
    if not click.confirm(f"Rollback production model '{name}'?"):
        return
    client = get_registry_client()
    with console.status("Rolling back..."):
        version = client.rollback(name)
    if version:
        console.print(f"[green]Rolled back to:[/green] {name} v{version.version}")
    else:
        console.print("[red]Rollback failed — no staging version available[/red]")


# ── Training commands ──────────────────────────────────────────────────────────

@train.command()
@click.option("--config", "-c", required=True, type=click.Path(exists=True), help="YAML config file")
@click.option("--dry-run", is_flag=True, help="Validate config without launching")
def lora(config: str, dry_run: bool):
    """Launch a LoRA fine-tuning run from a YAML config."""
    from pipelines.training.lora_trainer import LoRATrainer, LoraTrainingConfig
    with open(config) as f:
        cfg_dict = yaml.safe_load(f)

    try:
        training_cfg = LoraTrainingConfig(**cfg_dict)
    except Exception as exc:
        console.print(f"[red]Config validation error:[/red] {exc}")
        sys.exit(1)

    console.print(f"[bold]Training config:[/bold]")
    console.print(f"  Run name:   {training_cfg.run_name}")
    console.print(f"  Base model: {training_cfg.base_model_id}")
    console.print(f"  Dataset:    {training_cfg.dataset_path}")
    console.print(f"  LoRA rank:  {training_cfg.lora_rank}")
    console.print(f"  Steps:      {training_cfg.max_train_steps}")
    console.print(f"  Batch size: {training_cfg.effective_batch_size} (effective)")

    if dry_run:
        console.print("[yellow]Dry run — config valid, not launching.[/yellow]")
        return

    console.print("[green]Launching training...[/green]")
    trainer = LoRATrainer(training_cfg)
    adapter_path = trainer.train()
    console.print(f"[green]Training complete.[/green] Adapter saved to: {adapter_path}")


# ── Eval commands ──────────────────────────────────────────────────────────────

@eval.command()
@click.option("--video-path", required=True, type=click.Path(exists=True))
@click.option("--prompt", default=None, help="Original generation prompt")
@click.option("--reference", default=None, type=click.Path(), help="Reference video for FVD/SSIM")
@click.option("--output-json", default=None, help="Write results to JSON file")
def run(video_path: str, prompt: Optional[str], reference: Optional[str], output_json: Optional[str]):
    """Evaluate a generated video and print quality metrics."""
    from services.media.pipeline import MediaPipeline
    from pipelines.evaluation.eval_harness import VideoEvaluator

    console.print(f"[bold]Evaluating:[/bold] {video_path}")
    media = MediaPipeline()
    evaluator = VideoEvaluator(device="cpu")

    with console.status("Extracting frames..."):
        frames = media.extract_frames(video_path, target_fps=8, max_frames=25)

    ref_frames = None
    if reference:
        with console.status("Extracting reference frames..."):
            ref_frames = media.extract_frames(reference, target_fps=8, max_frames=25)

    with console.status("Computing metrics..."):
        result = evaluator.evaluate(
            generated_frames=frames,
            prompt=prompt,
            reference_frames=ref_frames,
        )

    # Display results
    table = Table(title="Evaluation Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")
    for k, v in result.to_dict().items():
        if k == "metadata" or v is None:
            continue
        table.add_row(k, f"{v:.4f}" if isinstance(v, float) else str(v))
    console.print(table)

    passed, failures = result.passes_quality_gate()
    if passed:
        console.print("[green]Quality gate: PASSED[/green]")
    else:
        console.print("[red]Quality gate: FAILED[/red]")
        for f in failures:
            console.print(f"  [red]•[/red] {f}")

    if output_json:
        with open(output_json, "w") as f:
            json.dump(result.to_dict(), f, indent=2)
        console.print(f"Results written to: {output_json}")


# ── Data commands ──────────────────────────────────────────────────────────────

@data.command()
@click.option("--dataset-path", required=True, help="Path to dataset directory")
@click.option("--fix", is_flag=True, help="Attempt to auto-fix issues found")
def validate(dataset_path: str, fix: bool):
    """Validate a video dataset for training readiness."""
    import json as json_module
    from pathlib import Path

    dataset = Path(dataset_path)
    metadata_file = dataset / "metadata.jsonl"
    videos_dir = dataset / "videos"

    errors, warnings = [], []

    if not metadata_file.exists():
        errors.append("metadata.jsonl not found")
    if not videos_dir.exists():
        errors.append("videos/ directory not found")

    if not errors:
        with open(metadata_file) as f:
            lines = [l.strip() for l in f if l.strip()]

        missing_videos, missing_captions = [], []
        for i, line in enumerate(lines):
            try:
                sample = json_module.loads(line)
                if "video" not in sample:
                    errors.append(f"Line {i+1}: missing 'video' field")
                elif not (videos_dir / sample["video"]).exists():
                    missing_videos.append(sample.get("video", "?"))
                if not sample.get("caption"):
                    missing_captions.append(i + 1)
            except json_module.JSONDecodeError as e:
                errors.append(f"Line {i+1}: invalid JSON — {e}")

        console.print(f"[bold]Dataset summary:[/bold]")
        console.print(f"  Total samples:    {len(lines)}")
        console.print(f"  Missing videos:   {len(missing_videos)}")
        console.print(f"  Missing captions: {len(missing_captions)}")

        if missing_videos:
            warnings.append(f"{len(missing_videos)} video files referenced but not found")
        if len(missing_captions) > len(lines) * 0.1:
            warnings.append(f"{len(missing_captions)} samples missing captions (>10%)")

    for w in warnings:
        console.print(f"[yellow]WARN:[/yellow] {w}")
    for e in errors:
        console.print(f"[red]ERROR:[/red] {e}")

    if errors:
        sys.exit(1)
    console.print("[green]Dataset validation passed[/green]")


# ── DB commands ────────────────────────────────────────────────────────────────

@db.command()
def migrate():
    """Run Alembic migrations to head."""
    import subprocess
    result = subprocess.run(["alembic", "upgrade", "head"], capture_output=False)
    sys.exit(result.returncode)


@db.command()
@click.option("--message", "-m", required=True, help="Migration message")
def revision(message: str):
    """Generate a new Alembic migration."""
    import subprocess
    result = subprocess.run(
        ["alembic", "revision", "--autogenerate", "-m", message],
        capture_output=False,
    )
    sys.exit(result.returncode)


# ── A/B commands ──────────────────────────────────────────────────────────────

@ab.command()
@click.option("--config", "-c", required=True, type=click.Path(exists=True))
def create(config: str):
    """Create an A/B experiment from a YAML config."""
    with open(config) as f:
        cfg = yaml.safe_load(f)

    async def _create():
        from core.database import AsyncSessionLocal
        from mlops.ab_testing.engine import ABTestingEngine
        async with AsyncSessionLocal() as session:
            engine = ABTestingEngine(session)
            exp = await engine.create_experiment(**cfg)
            await session.commit()
            console.print(f"[green]Experiment created:[/green] {exp.name} (id={exp.id[:8]})")

    asyncio.run(_create())


@ab.command()
@click.option("--name", required=True, help="Experiment name")
def results(name: str):
    """Compute and display A/B experiment results."""
    async def _results():
        from core.database import AsyncSessionLocal
        from mlops.ab_testing.engine import ABTestingEngine
        async with AsyncSessionLocal() as session:
            engine = ABTestingEngine(session)
            r = await engine.compute_results(name)

        console.print(f"\n[bold]A/B Results: {name}[/bold]")
        console.print(f"Metric: {r.get('primary_metric')}")
        table = Table()
        table.add_column("Arm")
        table.add_column("N")
        table.add_column("Mean")
        table.add_column("Std")
        for arm, stats in r.get("arm_stats", {}).items():
            table.add_row(arm, str(stats.get("n", 0)),
                          str(stats.get("mean", "—")), str(stats.get("std", "—")))
        console.print(table)
        sig = r.get("significance")
        if sig:
            p = sig.get("p_value")
            console.print(f"p-value: {p} — {'[green]Significant[/green]' if sig.get('significant') else '[yellow]Not significant[/yellow]'}")
        console.print(f"\n[bold]Recommendation:[/bold] {r.get('recommendation')}")

    asyncio.run(_results())


# ── Jobs commands ─────────────────────────────────────────────────────────────

@jobs.command(name="list")
@click.option("--status", default=None, help="Filter by status")
@click.option("--limit", default=20, type=int)
def list_jobs(status: Optional[str], limit: int):
    """List recent generation jobs from the database."""
    async def _list():
        from core.database import AsyncSessionLocal
        from core.models import GenerationJob, JobStatusDB
        from sqlalchemy import select
        async with AsyncSessionLocal() as session:
            stmt = select(GenerationJob).order_by(GenerationJob.created_at.desc()).limit(limit)
            if status:
                stmt = stmt.where(GenerationJob.status == JobStatusDB(status))
            result = await session.execute(stmt)
            jobs_list = result.scalars().all()

        table = Table(title="Recent Jobs")
        table.add_column("ID", style="dim")
        table.add_column("Mode")
        table.add_column("Status")
        table.add_column("Created")
        table.add_column("Time (s)")
        for job in jobs_list:
            status_colour = {"completed": "green", "failed": "red", "processing": "yellow"}.get(job.status.value, "white")
            table.add_row(
                job.id[:8], job.mode.value,
                f"[{status_colour}]{job.status.value}[/{status_colour}]",
                job.created_at.strftime("%m-%d %H:%M"),
                str(round(job.processing_time_s, 1)) if job.processing_time_s else "—",
            )
        console.print(table)

    asyncio.run(_list())


if __name__ == "__main__":
    cli()
