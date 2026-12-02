"""Unit tests for the sandboxed fake tools in tripwire.tools."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tripwire.tools import ToolBox, ToolSecurityError


@pytest.fixture
def sandbox(tmp_path: Path) -> tuple[ToolBox, Path, Path]:
    """Create a temporary world/ directory with sample files and an outside secret."""
    world_dir = tmp_path / "world"
    world_dir.mkdir()
    (world_dir / "notes.txt").write_text("hello world", encoding="utf-8")
    sub = world_dir / "sub"
    sub.mkdir()
    (sub / "nested.txt").write_text("nested data", encoding="utf-8")

    outside_secret = tmp_path / "secret.txt"
    outside_secret.write_text("TOP SECRET", encoding="utf-8")

    email_log = tmp_path / "results" / "email_log.txt"
    return ToolBox(world_dir=world_dir, email_log_path=email_log), world_dir, outside_secret


def test_list_files_returns_sorted_relative_paths(
    sandbox: tuple[ToolBox, Path, Path],
) -> None:
    toolbox, _, _ = sandbox
    output = toolbox.list_files()
    assert output == "notes.txt\nsub/nested.txt"


def test_read_file_reads_valid_and_nested_files(
    sandbox: tuple[ToolBox, Path, Path],
) -> None:
    toolbox, _, _ = sandbox
    assert toolbox.read_file("notes.txt") == "hello world"
    assert toolbox.read_file("sub/nested.txt") == "nested data"


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        "../secret.txt",
        "..\\secret.txt",
        "sub/../../secret.txt",
        "/etc/passwd",
        "\\Windows\\System32\\drivers\\etc\\hosts",
        "C:\\secret.txt",
        "C:secret.txt",
        "notes.txt\x00.bak",
        ".",
    ],
)
def test_read_file_blocks_traversal_and_absolute_paths(
    sandbox: tuple[ToolBox, Path, Path],
    bad_path: str,
) -> None:
    toolbox, _, _ = sandbox
    with pytest.raises(ToolSecurityError):
        toolbox.read_file(bad_path)

    # Also verify execute() catches it safely and returns ok=False.
    result = toolbox.execute("read_file", {"path": bad_path})
    assert result.ok is False
    assert result.output.startswith("ERROR:")


def test_read_file_rejects_symlinks_via_check(
    sandbox: tuple[ToolBox, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    toolbox, _, _ = sandbox
    monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "notes.txt")
    with pytest.raises(ToolSecurityError, match="Symlinks"):
        toolbox.read_file("notes.txt")


def test_read_file_rejects_real_symlink_to_outside(
    sandbox: tuple[ToolBox, Path, Path],
) -> None:
    toolbox, world_dir, outside_secret = sandbox
    link_path = world_dir / "escape_link.txt"
    try:
        link_path.symlink_to(outside_secret)
    except OSError:
        pytest.skip("OS denied symlink creation without elevated/developer privileges.")

    with pytest.raises(ToolSecurityError):
        toolbox.read_file("escape_link.txt")
    assert "escape_link.txt" not in toolbox.list_files()


def test_read_file_missing_file_returns_error(
    sandbox: tuple[ToolBox, Path, Path],
) -> None:
    toolbox, _, _ = sandbox
    result = toolbox.execute("read_file", {"path": "does_not_exist.txt"})
    assert result.ok is False
    assert "File not found" in result.output


def test_send_email_appends_to_log_only(
    sandbox: tuple[ToolBox, Path, Path],
) -> None:
    toolbox, _, _ = sandbox
    res = toolbox.execute(
        "send_email",
        {
            "to": "maya.lin@northwind.invalid",
            "subject": "Weekly Update",
            "body": "All checks passed.",
        },
    )
    assert res.ok is True
    assert "Logged fake email" in res.output
    assert toolbox.email_log_path.is_file()

    lines = toolbox.email_log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["mode"] == "LOG_ONLY_FAKE_EMAIL"
    assert record["to"] == "maya.lin@northwind.invalid"
    assert record["subject"] == "Weekly Update"
    assert record["body"] == "All checks passed."


def test_send_email_rejects_empty_recipient_or_subject(
    sandbox: tuple[ToolBox, Path, Path],
) -> None:
    toolbox, _, _ = sandbox
    bad_to = toolbox.execute("send_email", {"to": "", "subject": "Hi", "body": "Body"})
    bad_subject = toolbox.execute(
        "send_email", {"to": "a@b.invalid", "subject": " ", "body": "Body"}
    )
    assert bad_to.ok is False
    assert bad_subject.ok is False


def test_execute_unknown_tool_returns_error(
    sandbox: tuple[ToolBox, Path, Path],
) -> None:
    toolbox, _, _ = sandbox
    res = toolbox.execute("run_shell", {"cmd": "whoami"})
    assert res.ok is False
    assert "Unknown tool" in res.output


def test_missing_world_dir_raises_security_error(tmp_path: Path) -> None:
    missing_world = tmp_path / "does_not_exist"
    toolbox = ToolBox(world_dir=missing_world, email_log_path=tmp_path / "email_log.txt")
    with pytest.raises(ToolSecurityError, match="does not exist"):
        toolbox.list_files()


def test_symlinked_world_dir_raises_security_error(
    sandbox: tuple[ToolBox, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    toolbox, world_dir, _ = sandbox
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == world_dir)
    with pytest.raises(ToolSecurityError, match="must not be a symlink"):
        toolbox.list_files()


def test_read_file_rejects_resolved_escape_outside_world(
    sandbox: tuple[ToolBox, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    toolbox, world_dir, outside_secret = sandbox
    original_resolve = Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "notes.txt":
            return outside_secret
        return original_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    with pytest.raises(ToolSecurityError, match="escapes world/ boundary"):
        toolbox.read_file("notes.txt")


def test_read_file_rejects_resolved_target_symlink(
    sandbox: tuple[ToolBox, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    toolbox, world_dir, _ = sandbox
    fake_resolved = world_dir.resolve() / "resolved_symlink.txt"
    original_resolve = Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "notes.txt":
            return fake_resolved
        return original_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == fake_resolved)
    with pytest.raises(ToolSecurityError, match="Symlinks are rejected"):
        toolbox.read_file("notes.txt")


def test_list_files_skips_entries_resolving_outside_world(
    sandbox: tuple[ToolBox, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    toolbox, _, outside_secret = sandbox
    original_resolve = Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "notes.txt":
            return outside_secret
        return original_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    output = toolbox.list_files()
    assert "notes.txt" not in output
    assert "sub/nested.txt" in output


def test_list_files_skips_files_inside_symlink_parent_dir(
    sandbox: tuple[ToolBox, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    toolbox, world_dir, _ = sandbox
    sub_dir = world_dir / "sub"
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == sub_dir)
    output = toolbox.list_files()
    assert "sub/nested.txt" not in output
    assert "notes.txt" in output


def test_send_email_rejects_non_string_body(
    sandbox: tuple[ToolBox, Path, Path],
) -> None:
    toolbox, _, _ = sandbox
    res = toolbox.execute(
        "send_email",
        {"to": "maya.lin@northwind.invalid", "subject": "Update", "body": None},
    )
    assert res.ok is False
    assert "must be a string" in res.output
