"""Discover containerized services and infer Docker build contexts for CD."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

_OCI_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_BUILD_CONTEXT_COMMENT_RE = re.compile(r"^\s*#\s*build-context\s*:\s*(\S+)\s*$", re.IGNORECASE)
_COPY_OR_ADD_RE = re.compile(r"^\s*(?:COPY|ADD)\s+(.+)$", re.IGNORECASE)
_SKIP_DIRS = {".git", ".github", ".venv", "venv", "tests", "docs", "scripts", "src"}


def _infer_context(repo_root: Path, dockerfile: Path, service: str) -> str:
    """Infer build context from `# build-context:` override or COPY/ADD paths."""
    rel_dir = dockerfile.parent.relative_to(repo_root).as_posix()
    text = dockerfile.read_text(encoding="utf-8")

    for line in text.splitlines():
        match = _BUILD_CONTEXT_COMMENT_RE.match(line)
        if match:
            return match.group(1)

    for line in text.splitlines():
        match = _COPY_OR_ADD_RE.match(line)
        if not match:
            continue
        tokens = [tok for tok in match.group(1).split() if not tok.startswith("--")]
        if len(tokens) < 2:
            continue
        sources = tokens[:-1]
        for src in sources:
            cleaned = src.lstrip("./")
            if cleaned.startswith((f"{service}/", f"{rel_dir}/", "src/", "tests/", "requirements")):
                return "."
            # If the source exists at repo root but not inside the Dockerfile's own directory,
            # the Dockerfile expects repo-root context.
            if (repo_root / cleaned).exists() and not (dockerfile.parent / cleaned).exists():
                return "."

    return rel_dir


def discover_services(
    repo_root: Path,
    *,
    service_filter: str | None = None,
) -> list[dict[str, str]]:
    """Scan `<service>/Dockerfile` and `docker/<service>/Dockerfile` in `repo_root`."""
    candidates: list[tuple[str, Path]] = []

    for df in sorted(repo_root.glob("*/Dockerfile")):
        service = df.parent.name.lower()
        if service in _SKIP_DIRS or service == "docker" or service.startswith("."):
            continue
        candidates.append((service, df))

    docker_dir = repo_root / "docker"
    if docker_dir.is_dir():
        for df in sorted(docker_dir.glob("*/Dockerfile")):
            service = df.parent.name.lower()
            if service.startswith("."):
                continue
            candidates.append((service, df))

    seen: set[str] = set()
    discovered: list[dict[str, str]] = []
    for service, df in sorted(candidates, key=lambda item: item[0]):
        if not _OCI_NAME_RE.match(service):
            raise ValueError(f"Invalid OCI service name {service!r} from {df}")
        if service in seen:
            raise ValueError(f"Duplicate Dockerfile discovered for service {service!r}")
        seen.add(service)

        if service_filter and service != service_filter.strip().lower():
            continue

        discovered.append(
            {
                "service": service,
                "dockerfile": df.relative_to(repo_root).as_posix(),
                "context": _infer_context(repo_root, df, service),
            }
        )

    return discovered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Discover Dockerfiles for GHCR CD matrix.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--service", default="", help="Optional single service name filter")
    parser.add_argument(
        "--github-output",
        type=Path,
        default=None,
        help="Optional $GITHUB_OUTPUT file path to append matrix outputs",
    )
    args = parser.parse_args(argv)

    services = discover_services(args.root.resolve(), service_filter=args.service or None)
    matrix_json = json.dumps({"include": services}, separators=(",", ":"))
    has_services = "true" if services else "false"

    if args.github_output is not None:
        with args.github_output.open("a", encoding="utf-8") as fh:
            fh.write(f"matrix={matrix_json}\n")
            fh.write(f"has_services={has_services}\n")
    else:
        print(matrix_json)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
