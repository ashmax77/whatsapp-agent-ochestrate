"""Abuse controls that run before the orchestrator."""

from typing import Set

from app.config import settings

DEFAULT_INTERNAL_SECRET = "pizza-internal-dev-secret"
LOCAL_APP_ENVS = {"development", "local", "test"}


def app_env() -> str:
    return (settings.APP_ENV or "development").strip().lower() or "development"


def is_local_development() -> bool:
    return app_env() in LOCAL_APP_ENVS


def assert_internal_secret(secret: str | None = None, environment: str | None = None) -> str:
    """Require a configured secret, and refuse the development default outside local work."""
    value = (secret if secret is not None else settings.INTERNAL_SECRET) or ""
    value = value.strip()
    env = (environment if environment is not None else app_env()).strip().lower() or "development"
    if not value:
        raise RuntimeError("INTERNAL_SECRET must be set")
    if env not in LOCAL_APP_ENVS and value == DEFAULT_INTERNAL_SECRET:
        raise RuntimeError("INTERNAL_SECRET must be a unique value outside local development")
    return value


def blocked_user_ids() -> Set[str]:
    settings.refresh_from_env()
    return {part.strip() for part in (settings.BLOCKED_USER_IDS or "").split(",") if part.strip()}


def is_blocked_user(user_id: str) -> bool:
    return bool(user_id) and user_id in blocked_user_ids()
