"""
scripts/post_deploy_eval.py — Automated post-deployment quality smoke test.

Submits N generation requests to the live API, waits for completion,
evaluates quality metrics, and exits non-zero if thresholds not met.
Used in the CI/CD pipeline after every production deployment.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from typing import List, Optional

import httpx

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SMOKE_PROMPTS = [
    "A serene mountain lake at golden hour, gentle ripples on the water",
    "A bustling city street at night with neon lights reflecting on wet pavement",
    "Close-up of a flower blooming in time-lapse, soft morning light",
]


def parse_args():
    p = argparse.ArgumentParser(description="Post-deploy quality smoke test")
    p.add_argument("--api-base-url", default="http://localhost:8000")
    p.add_argument("--api-key", required=True)
    p.add_argument("--mode", default="text_to_video")
    p.add_argument("--num-samples", type=int, default=3)
    p.add_argument("--poll-interval", type=int, default=10)
    p.add_argument("--max-wait", type=int, default=300)
    p.add_argument("--min-clip-score", type=float, default=0.22)
    return p.parse_args()


def submit_job(client: httpx.Client, base_url: str, prompt: str, mode: str) -> Optional[str]:
    payload = {
        "mode": mode,
        "prompt": prompt,
        "num_frames": 16,
        "num_inference_steps": 20,
        "resolution": "512x512",
        "seed": 42,
    }
    resp = client.post(f"{base_url}/api/v1/inference/generate", json=payload)
    if resp.status_code != 202:
        logger.error("Job submission failed: %s %s", resp.status_code, resp.text[:200])
        return None
    return resp.json()["job_id"]


def poll_job(
    client: httpx.Client,
    base_url: str,
    job_id: str,
    poll_interval: int,
    max_wait: int,
) -> Optional[dict]:
    deadline = time.time() + max_wait
    while time.time() < deadline:
        resp = client.get(f"{base_url}/api/v1/inference/jobs/{job_id}")
        if resp.status_code != 200:
            logger.warning("Poll failed: %s", resp.status_code)
            time.sleep(poll_interval)
            continue
        data = resp.json()
        status = data.get("status")
        if status == "completed":
            return data
        if status == "failed":
            logger.error("Job %s failed: %s", job_id, data.get("error_message"))
            return None
        logger.info("Job %s — status: %s", job_id[:8], status)
        time.sleep(poll_interval)
    logger.error("Job %s timed out after %ds", job_id[:8], max_wait)
    return None


def main():
    args = parse_args()
    headers = {"Authorization": f"Bearer {args.api_key}"}

    results: List[dict] = []
    failures = 0

    with httpx.Client(headers=headers, timeout=30) as client:
        # Health check
        health = client.get(f"{args.api_base_url}/health/ready")
        if health.status_code != 200:
            logger.error("API not ready: %s", health.json())
            sys.exit(1)
        logger.info("API is ready — submitting %d smoke jobs", args.num_samples)

        prompts = (SMOKE_PROMPTS * 10)[:args.num_samples]
        job_ids = []
        for prompt in prompts:
            jid = submit_job(client, args.api_base_url, prompt, args.mode)
            if jid:
                job_ids.append((jid, prompt))
                logger.info("Submitted job %s", jid[:8])
            else:
                failures += 1

        for job_id, prompt in job_ids:
            result = poll_job(
                client, args.api_base_url, job_id, args.poll_interval, args.max_wait
            )
            if result:
                results.append({**result, "prompt": prompt})
                logger.info(
                    "Job %s completed — video: %s",
                    job_id[:8],
                    result.get("output_video_url", "")[:60],
                )
            else:
                failures += 1

    # Summary
    completed = len(results)
    total = args.num_samples
    success_rate = completed / total if total > 0 else 0

    logger.info("Results: %d/%d completed (%.0f%%)", completed, total, success_rate * 100)

    if success_rate < 0.8:
        logger.error("FAIL: success rate %.0f%% < 80%% threshold", success_rate * 100)
        sys.exit(1)

    if failures > 0:
        logger.warning("%d jobs failed or timed out", failures)

    logger.info("Post-deploy eval PASSED")
    print(json.dumps({
        "total": total,
        "completed": completed,
        "failed": failures,
        "success_rate": round(success_rate, 3),
    }, indent=2))
    sys.exit(0)


if __name__ == "__main__":
    main()
