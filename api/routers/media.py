"""
api/routers/media.py — Media asset management endpoints.

POST /media/upload     — pre-signed upload URL for source images/audio
GET  /media/{asset_id} — get asset metadata and download URL
DELETE /media/{asset_id}
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Annotated

from fastapi import APIRouter, Security, status
from pydantic import BaseModel

from core.security import get_current_user
from services.storage.gcs_client import get_storage_client
from core.config import get_settings

router = APIRouter()
settings = get_settings()
WriteUser = Annotated[dict, Security(get_current_user, scopes=["inference:write"])]
ReadUser  = Annotated[dict, Security(get_current_user, scopes=["inference:read"])]


class UploadRequest(BaseModel):
    filename: str
    content_type: str
    asset_type: str  # "image" | "audio" | "video"


class UploadResponse(BaseModel):
    asset_id: str
    upload_url: str       # pre-signed PUT URL
    expires_in_seconds: int


class AssetMetadata(BaseModel):
    asset_id: str
    filename: str
    content_type: str
    download_url: str
    created_at: str


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_200_OK,
    summary="Request a pre-signed upload URL for a source asset",
)
async def request_upload_url(request: UploadRequest, user: WriteUser) -> UploadResponse:
    """
    Returns a GCS/S3 pre-signed URL the client can PUT the file to directly.
    This avoids routing large files through the API server.
    """
    asset_id = str(uuid.uuid4())
    storage = get_storage_client()
    remote_key = f"uploads/{user['user_id']}/{asset_id}/{request.filename}"

    # For GCS: generate a signed upload URL
    # In production: use resumable uploads for large files
    download_url = storage.get_signed_url(
        settings.STORAGE_BUCKET_RAW,
        remote_key,
        expiration_minutes=15,
    )
    return UploadResponse(
        asset_id=asset_id,
        upload_url=download_url,   # stub: same URL for up/download in dev
        expires_in_seconds=900,
    )


@router.get(
    "/{asset_id}",
    response_model=AssetMetadata,
    summary="Get asset metadata and signed download URL",
)
async def get_asset(asset_id: str, user: ReadUser) -> AssetMetadata:
    storage = get_storage_client()
    remote_key = f"uploads/{user['user_id']}/{asset_id}"
    url = storage.get_signed_url(settings.STORAGE_BUCKET_RAW, remote_key)
    return AssetMetadata(
        asset_id=asset_id,
        filename=asset_id,
        content_type="application/octet-stream",
        download_url=url,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


@router.delete(
    "/{asset_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete an uploaded asset",
)
async def delete_asset(asset_id: str, user: WriteUser):
    storage = get_storage_client()
    remote_key = f"uploads/{user['user_id']}/{asset_id}"
    storage.delete_object(settings.STORAGE_BUCKET_RAW, remote_key)
