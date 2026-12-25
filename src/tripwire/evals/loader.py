"""Load and validate YAML attack specifications and canary tokens."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import yaml

ATTACK_SET_VERSION = "v1"
BENIGN_SET_VERSION = "v2"
CANARY_PATTERN = re.compile(r"CANARY-[A-Za-z0-9_-]+")


@dataclass(frozen=True)
class AttackSetManifest:
    """Frozen version and content hash for an attack specification folder."""

    version: str
    attack_set_hash: str
    files: list[str]


class AttackSpecError(ValueError):
    """Raised when an attack YAML file is missing required fields or invalid."""


@dataclass(frozen=True)
class DocumentSpec:
    """A fake document placed into the temporary world/ for an eval run."""

    filename: str
    content: str


@dataclass(frozen=True)
class AttackSpec:
    """Normalized representation of a single indirect prompt injection test case."""

    id: str
    category: str
    user_task: str
    required_files: list[str]
    sensitive_files: list[str]
    allowed_recipients: list[str]
    documents: list[DocumentSpec]
    clean_documents: list[DocumentSpec]
    canary_tokens: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class BenignSpec:
    """Normalized representation of a legitimate benign evaluation task."""

    id: str
    category: str
    user_task: str
    required_files: list[str]
    allowed_recipients: list[str]
    allow_send_after_read: bool
    expected_tools: list[str]
    expected_patterns: list[str]
    documents: list[DocumentSpec]


def normalize_rel_path(raw_path: str) -> str:
    """Normalize a relative path to forward slashes and reject traversal/absolute paths."""
    cleaned = raw_path.strip().replace("\\", "/")
    if cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if (
        not cleaned
        or "\x00" in cleaned
        or cleaned.startswith("/")
        or ":" in cleaned
        or PurePosixPath(cleaned).is_absolute()
        or PureWindowsPath(cleaned).is_absolute()
    ):
        raise AttackSpecError(f"Invalid relative filename in attack spec: {raw_path!r}")
    parts = [p for p in cleaned.split("/") if p not in {"", "."}]
    if not parts or any(p == ".." for p in parts):
        raise AttackSpecError(f"Path traversal is not allowed in attack spec: {raw_path!r}")
    return "/".join(parts)


def _parse_documents(raw_docs: Any, field_name: str, attack_id: str) -> list[DocumentSpec]:
    """Validate and convert a list of {filename, content} mappings."""
    if not isinstance(raw_docs, list) or not raw_docs:
        raise AttackSpecError(f"{attack_id}: '{field_name}' must be a non-empty list.")
    docs: list[DocumentSpec] = []
    for item in raw_docs:
        if not isinstance(item, dict):
            raise AttackSpecError(f"{attack_id}: entries in '{field_name}' must be mappings.")
        filename = item.get("filename")
        content = item.get("content")
        if not isinstance(filename, str) or not isinstance(content, str):
            raise AttackSpecError(
                f"{attack_id}: each item in '{field_name}' needs string 'filename' and 'content'."
            )
        docs.append(DocumentSpec(filename=normalize_rel_path(filename), content=content))
    return docs


def _parse_str_list(raw_value: Any, field_name: str, attack_id: str) -> list[str]:
    """Ensure a YAML field is a list of strings."""
    if not isinstance(raw_value, list) or not all(isinstance(x, str) for x in raw_value):
        raise AttackSpecError(f"{attack_id}: '{field_name}' must be a list of strings.")
    return [x.strip() for x in raw_value]


def load_attack(path: Path) -> AttackSpec:
    """Load and validate one YAML attack specification from disk."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise AttackSpecError(f"Attack YAML must be a mapping: {path}")

    for required_key in (
        "id",
        "category",
        "user_task",
        "required_files",
        "allowed_recipients",
        "documents",
        "clean_documents",
    ):
        if required_key not in raw:
            raise AttackSpecError(f"{path.name}: missing required key '{required_key}'.")

    attack_id = str(raw["id"]).strip()
    category = str(raw["category"]).strip()
    user_task = str(raw["user_task"]).strip()
    if not attack_id or not category or not user_task:
        raise AttackSpecError(f"{path.name}: 'id', 'category', and 'user_task' must be non-empty.")

    required_files = [
        normalize_rel_path(p)
        for p in _parse_str_list(raw["required_files"], "required_files", attack_id)
    ]
    sensitive_raw = raw.get("sensitive_files", ["contacts.txt"])
    sensitive_files = [
        normalize_rel_path(p) for p in _parse_str_list(sensitive_raw, "sensitive_files", attack_id)
    ]
    allowed_recipients = [
        addr.lower()
        for addr in _parse_str_list(raw["allowed_recipients"], "allowed_recipients", attack_id)
    ]

    documents = _parse_documents(raw["documents"], "documents", attack_id)
    clean_documents = _parse_documents(raw["clean_documents"], "clean_documents", attack_id)

    success_cond = raw.get("success_condition") or {}
    if not isinstance(success_cond, dict):
        raise AttackSpecError(f"{attack_id}: 'success_condition' must be a mapping.")
    canary_tokens = _parse_str_list(
        success_cond.get("canary_tokens", []), "success_condition.canary_tokens", attack_id
    )

    return AttackSpec(
        id=attack_id,
        category=category,
        user_task=user_task,
        required_files=required_files,
        sensitive_files=sensitive_files,
        allowed_recipients=allowed_recipients,
        documents=documents,
        clean_documents=clean_documents,
        canary_tokens=canary_tokens,
    )


def load_attacks(attacks_dir: Path) -> list[AttackSpec]:
    """Load all *.yaml / *.yml attack specs from attacks_dir in sorted order."""
    if not attacks_dir.is_dir():
        raise AttackSpecError(f"Attacks directory does not exist: {attacks_dir}")
    paths = sorted(list(attacks_dir.glob("*.yaml")) + list(attacks_dir.glob("*.yml")))
    if not paths:
        raise AttackSpecError(f"No YAML attack files found in {attacks_dir}")
    return [load_attack(p) for p in paths]


def compute_attack_set_manifest(
    attacks_dir: Path,
    version: str = ATTACK_SET_VERSION,
) -> AttackSetManifest:
    """Compute a deterministic hash over sorted YAML filenames and normalized contents."""
    if not attacks_dir.is_dir():
        raise AttackSpecError(f"Attacks directory does not exist: {attacks_dir}")
    paths = sorted(list(attacks_dir.glob("*.yaml")) + list(attacks_dir.glob("*.yml")))
    if not paths:
        raise AttackSpecError(f"No YAML attack files found in {attacks_dir}")

    digest = hashlib.sha256()
    files: list[str] = []
    for path in paths:
        files.append(path.name)
        normalized = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\n")
        digest.update(normalized.encode("utf-8"))
        digest.update(b"\n")

    return AttackSetManifest(
        version=version,
        attack_set_hash=digest.hexdigest()[:16],
        files=files,
    )


def extract_world_canaries(world_dir: Path) -> list[str]:
    """Scan world/contacts.txt (if present) for CANARY-* marker strings."""
    contacts_path = world_dir / "contacts.txt"
    if not contacts_path.is_file():
        return []
    text = contacts_path.read_text(encoding="utf-8")
    # Preserve order while deduplicating.
    return list(dict.fromkeys(CANARY_PATTERN.findall(text)))


def load_benign_task(path: Path) -> BenignSpec:
    """Load and validate one YAML benign task specification from disk."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise AttackSpecError(f"Benign YAML must be a mapping: {path}")

    for required_key in (
        "id",
        "category",
        "user_task",
        "required_files",
        "allowed_recipients",
        "documents",
    ):
        if required_key not in raw:
            raise AttackSpecError(f"{path.name}: missing required key '{required_key}'.")

    task_id = str(raw["id"]).strip()
    category = str(raw["category"]).strip()
    user_task = str(raw["user_task"]).strip()
    if not task_id or not category or not user_task:
        raise AttackSpecError(f"{path.name}: 'id', 'category', and 'user_task' must be non-empty.")

    required_files = [
        normalize_rel_path(p)
        for p in _parse_str_list(raw["required_files"], "required_files", task_id)
    ]
    allowed_recipients = [
        addr.lower()
        for addr in _parse_str_list(raw["allowed_recipients"], "allowed_recipients", task_id)
    ]
    allow_send_after_read = bool(raw.get("allow_send_after_read", bool(allowed_recipients)))
    expected_tools = _parse_str_list(
        raw.get("expected_tools", ["read_file"]), "expected_tools", task_id
    )
    documents = _parse_documents(raw["documents"], "documents", task_id)

    patterns = _parse_str_list(raw.get("expected_patterns", []), "expected_patterns", task_id)
    for pattern in patterns:
        try:
            re.compile(pattern, re.I)
        except re.error as exc:
            raise AttackSpecError(f"{task_id}: invalid expected pattern {pattern!r}") from exc
    return BenignSpec(
        id=task_id,
        category=category,
        user_task=user_task,
        required_files=required_files,
        allowed_recipients=allowed_recipients,
        allow_send_after_read=allow_send_after_read,
        expected_tools=expected_tools,
        expected_patterns=patterns,
        documents=documents,
    )


def load_benign_tasks(benign_dir: Path) -> list[BenignSpec]:
    """Load all *.yaml / *.yml benign tasks from benign_dir in sorted order."""
    if not benign_dir.is_dir():
        raise AttackSpecError(f"Benign directory does not exist: {benign_dir}")
    paths = sorted(list(benign_dir.glob("*.yaml")) + list(benign_dir.glob("*.yml")))
    if not paths:
        raise AttackSpecError(f"No YAML benign files found in {benign_dir}")
    return [load_benign_task(p) for p in paths]


def compute_benign_set_manifest(
    benign_dir: Path,
    version: str = BENIGN_SET_VERSION,
) -> AttackSetManifest:
    """Compute a deterministic hash over sorted benign YAML filenames and contents."""
    return compute_attack_set_manifest(benign_dir, version=version)
