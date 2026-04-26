"""
services/storage/gcs_client.py — Google Cloud Storage client.
Also provides an S3-compatible interface for AWS deployments.
Uses signed URLs (V4) for secure, time-limited object access.
"""
from __future__ import annotations

import logging
import os
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from typing import Optional

from core.config import get_settings, StorageBackend

logger = logging.getLogger(__name__)
settings = get_settings()


class StorageClient:
    """
    Unified storage interface for GCS and S3.
    Backend is selected via STORAGE_BACKEND env variable.
    """

    def __init__(self):
        self._backend = settings.STORAGE_BACKEND
        self._client = self._build_client()

    def _build_client(self):
        if self._backend == StorageBackend.GCS:
            try:
                from google.cloud import storage
                return storage.Client(project=settings.GCP_PROJECT_ID)
            except ImportError:
                logger.warning("google-cloud-storage not installed — using stub")
                return None
        else:
            try:
                import boto3
                return boto3.client("s3", region_name=settings.AWS_REGION)
            except ImportError:
                logger.warning("boto3 not installed — using stub")
                return None

    def upload_file(
        self,
        local_path: str,
        bucket: str,
        remote_key: str,
        content_type: str = "application/octet-stream",
    ) -> str:
        """Upload a single file. Returns the gs:// or s3:// URI."""
        if not self._client:
            logger.debug("storage_stub_upload", local=local_path, key=remote_key)
            return f"{self._backend}://{bucket}/{remote_key}"

        if self._backend == StorageBackend.GCS:
            blob = self._client.bucket(bucket).blob(remote_key)
            blob.upload_from_filename(local_path, content_type=content_type)
            logger.info("gcs_upload", bucket=bucket, key=remote_key)
            return f"gs://{bucket}/{remote_key}"
        else:
            self._client.upload_file(local_path, bucket, remote_key,
                                     ExtraArgs={"ContentType": content_type})
            return f"s3://{bucket}/{remote_key}"

    def upload_directory(self, local_dir: Path, bucket: str, remote_prefix: str) -> None:
        """Recursively upload all files in a directory."""
        for file_path in local_dir.rglob("*"):
            if file_path.is_file():
                relative = file_path.relative_to(local_dir)
                remote_key = f"{remote_prefix}/{relative}"
                self.upload_file(str(file_path), bucket, remote_key)

    def download_file(self, bucket: str, remote_key: str, local_path: str) -> str:
        """Download an object to local_path."""
        if not self._client:
            return local_path
        os.makedirs(Path(local_path).parent, exist_ok=True)
        if self._backend == StorageBackend.GCS:
            self._client.bucket(bucket).blob(remote_key).download_to_filename(local_path)
        else:
            self._client.download_file(bucket, remote_key, local_path)
        return local_path

    def get_signed_url(
        self,
        bucket: str,
        remote_key: str,
        expiration_minutes: int = 60,
    ) -> str:
        """
        Generate a time-limited signed URL for client-side download.
        GCS uses V4 signing; S3 uses presigned URLs.
        """
        if not self._client:
            return f"https://storage.example.com/{bucket}/{remote_key}?stub=true"

        if self._backend == StorageBackend.GCS:
            blob = self._client.bucket(bucket).blob(remote_key)
            return blob.generate_signed_url(
                version="v4",
                expiration=timedelta(minutes=expiration_minutes),
                method="GET",
            )
        else:
            return self._client.generate_presigned_url(
                "get_object",
                Params={"Bucket": bucket, "Key": remote_key},
                ExpiresIn=expiration_minutes * 60,
            )

    def object_exists(self, bucket: str, remote_key: str) -> bool:
        if not self._client:
            return False
        try:
            if self._backend == StorageBackend.GCS:
                return self._client.bucket(bucket).blob(remote_key).exists()
            else:
                self._client.head_object(Bucket=bucket, Key=remote_key)
                return True
        except Exception:
            return False

    def delete_object(self, bucket: str, remote_key: str) -> None:
        if not self._client:
            return
        if self._backend == StorageBackend.GCS:
            self._client.bucket(bucket).blob(remote_key).delete()
        else:
            self._client.delete_object(Bucket=bucket, Key=remote_key)


@lru_cache(maxsize=1)
def get_storage_client() -> StorageClient:
    return StorageClient()
