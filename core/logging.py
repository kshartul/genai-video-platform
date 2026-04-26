"""
core/logging.py — Structured logging configuration.

Dev environment:  human-readable coloured output via structlog.
Production:       JSON lines — compatible with Cloud Logging / Datadog.
Includes:
  - Request ID injection into every log record
  - User ID injection from request.state
  - Celery task ID injection for worker logs
  - Automatic exc_info on ERROR+ for Sentry compatibility
"""
from __future__ import annotations

import logging
import sys
from typing import Any, Dict, Optional

import structlog
from structlog.types import EventDict, WrappedLogger


def _add_request_id(
    logger: WrappedLogger, method: str, event_dict: EventDict
) -> EventDict:
    """Inject request_id from contextvars if set."""
    try:
        from core.context import get_request_id
        rid = get_request_id()
        if rid:
            event_dict["request_id"] = rid
    except Exception:
        pass
    return event_dict


def _add_task_id(
    logger: WrappedLogger, method: str, event_dict: EventDict
) -> EventDict:
    """Inject Celery task_id when running inside a task."""
    try:
        from celery._state import get_current_task
        task = get_current_task()
        if task and task.request.id:
            event_dict["celery_task_id"] = task.request.id
            event_dict["celery_task_name"] = task.name
    except Exception:
        pass
    return event_dict


def _drop_color_message_key(
    logger: WrappedLogger, method: str, event_dict: EventDict
) -> EventDict:
    """Remove uvicorn's 'color_message' key from access logs."""
    event_dict.pop("color_message", None)
    return event_dict


def configure_logging(
    level: str = "INFO",
    json_logs: bool = False,
    service_name: str = "genai-video",
) -> None:
    """
    Call once at application startup.
    json_logs=True in production, False in development.
    """
    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        _add_request_id,
        _add_task_id,
        _drop_color_message_key,
        structlog.processors.StackInfoRenderer(),
    ]

    if json_logs:
        # Production: JSON lines
        renderer = structlog.processors.JSONRenderer()
    else:
        # Development: coloured human-readable
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelName(level.upper())
        ),
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers = [handler]
    root_logger.setLevel(level.upper())

    # Silence noisy third-party loggers
    for noisy in ["httpx", "httpcore", "urllib3", "botocore", "google.auth"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)

    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


# ── Context variable helpers ───────────────────────────────────────────────────
# core/context.py would import from here, but we keep it self-contained.

import contextvars as _cv

_request_id_var: _cv.ContextVar[Optional[str]] = _cv.ContextVar(
    "request_id", default=None
)


def set_request_id(request_id: str) -> None:
    _request_id_var.set(request_id)
    structlog.contextvars.bind_contextvars(request_id=request_id)


def get_request_id() -> Optional[str]:
    return _request_id_var.get()


def bind_user(user_id: str, scopes: list) -> None:
    structlog.contextvars.bind_contextvars(user_id=user_id, scopes=scopes)


def clear_context() -> None:
    structlog.contextvars.clear_contextvars()
    _request_id_var.set(None)
