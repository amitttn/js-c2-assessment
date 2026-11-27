"""Static checks for the Docker packaging (Phase 7).

WHY: Docker is not available in every CI or dev shell, so these tests check the security
invariants of `Dockerfile`, `.dockerignore`, and `docker-compose.yml` as text and YAML.
They never read the real `.env` and never call Docker.
"""

from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _dockerignore_patterns() -> set[str]:
    """Return the non-comment, non-blank patterns from `.dockerignore`.

    Returns:
        The set of ignore patterns, stripped of surrounding whitespace.
    """
    lines = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    return {line.strip() for line in lines if line.strip() and not line.strip().startswith("#")}


def _compose_api_service() -> dict:
    """Load the `api` service from `docker-compose.yml`.

    Returns:
        The parsed `api` service mapping.
    """
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    return compose["services"]["api"]


def test_dockerfile_runs_as_non_root_user() -> None:
    """The container never runs as root, and the USER is set after the code is copied."""
    lines = [line.strip() for line in (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines()]

    user_lines = [line for line in lines if line.startswith("USER ")]
    assert user_lines == ["USER app"]
    assert all(line != "USER root" for line in lines)


def test_dockerfile_bakes_index_and_docs_into_image() -> None:
    """The index in `data/` and the knowledge base in `docs/` are copied at build time."""
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert "COPY data/ ./data/" in dockerfile
    assert "COPY docs/ ./docs/" in dockerfile


def test_dockerfile_uses_python_314_slim_and_no_secrets() -> None:
    """The base image matches the local `.venv`, and no API key is written into the image."""
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert "FROM python:3.14-slim" in dockerfile
    assert "API_KEY" not in dockerfile


@pytest.mark.parametrize("pattern", [".env*", ".venv"])
def test_dockerignore_excludes_secrets_and_venv(pattern: str) -> None:
    """Real `.env` values and the local virtualenv must never enter the image."""
    assert pattern in _dockerignore_patterns()


@pytest.mark.parametrize("required", ["data", "data/", "docs", "docs/", "app", "scripts"])
def test_dockerignore_never_excludes_runtime_inputs(required: str) -> None:
    """The index, knowledge base, and source directories must stay in the build context."""
    assert required not in _dockerignore_patterns()


def test_compose_publishes_port_on_localhost_only() -> None:
    """The API port is reachable from this machine only, not from the LAN."""
    ports = _compose_api_service()["ports"]

    assert ports == ["127.0.0.1:8000:8000"]


def test_compose_loads_secrets_from_env_file_not_image() -> None:
    """Runtime secrets come from the host's `.env` via `env_file`, not from `environment:` in the file."""
    service = _compose_api_service()

    assert service["env_file"] == ".env"
    assert "environment" not in service


def test_compose_hardens_container_privileges() -> None:
    """The container drops all Linux capabilities and cannot gain new privileges."""
    service = _compose_api_service()

    assert service["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in service["security_opt"]
    assert service.get("privileged", False) is False


def test_compose_mounts_only_logs_volume() -> None:
    """Only the audit log directory is a writable bind mount. The index is baked into the image."""
    volumes = _compose_api_service()["volumes"]

    assert volumes == ["./logs:/app/logs"]
