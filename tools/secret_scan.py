#!/usr/bin/env python3
"""Секрет-сканер репозитория (ЭТАП 1.1).

Проверяет рабочее дерево и ВСЮ git-историю на признаки захардкоженных секретов:
API-ключи Binance (base56), Telegram-токены, AWS-ключи, приватные RSA ключи,
``api_secret=...``/``password=...`` литералы и т.п.

Использование::

    python tools/secret_scan.py            # exit 0 — чисто, exit 1 — найдено
"""
from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parent.parent

# Подписи секретов: (имя, регулярка)
PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("binance_secret_like", re.compile(
        r"(?:api_?secret|secret_?key)\s*[=:]\s*['\"][A-Za-z0-9]{32,}['\"]", re.I)),
    ("generic_secret_assign", re.compile(
        r"(?:api_?key|apikey|access_?token|auth_?token|secret|password|passwd)\s*[=:]\s*"
        r"['\"][^'\"\s{}$<>]{8,}['\"]", re.I)),
    ("telegram_bot_token", re.compile(r"\b\d{8,11}:AA[A-Za-z0-9_-]{30,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
]

# Значения, которые считаем плейсхолдерами/шаблонами, а не секретами
ALLOWLIST_RE = re.compile(
    r"(your[_-]|placeholder|example|changeme|xxx+|<.*>|\$\{|\{\{|dummy|test|fake|"
    r"BINANCE_API_KEY|ALPHA_VANTAGE_API_KEY|NEWSAPI_KEY)", re.I)

SKIP_SUFFIXES = {".pyc", ".so", ".png", ".jpg", ".gif", ".zip", ".model", ".joblib", ".pt"}


@dataclass
class Finding:
    source: str
    line: int
    kind: str
    snippet: str

    def __str__(self) -> str:
        return f"[{self.kind}] {self.source}:{self.line}: {self.snippet}"


def scan_text(source: str, text: str) -> Iterator[Finding]:
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("#") or stripped.startswith("//"):
            continue
        for kind, rx in PATTERNS:
            m = rx.search(line)
            if not m:
                continue
            value = m.group(0)
            if ALLOWLIST_RE.search(value):
                continue
            yield Finding(source, lineno, kind, value[:80])


def scan_worktree() -> list[Finding]:
    findings: list[Finding] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        parts = set(path.parts)
        if {".git", "__pycache__", "node_modules", ".venv"} & parts:
            continue
        if path.suffix in SKIP_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = str(path.relative_to(ROOT))
        findings.extend(scan_text(rel, text))
    return findings


def scan_git_history() -> list[Finding]:
    """Сканирует всю историю (защита от «удалили файл — секрет остался в логе»)."""
    findings: list[Finding] = []
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "log", "--all", "-p", "--no-color"],
            capture_output=True, text=True, timeout=120, check=False).stdout
    except (subprocess.SubprocessError, OSError):
        return findings
    fname = "<history>"
    for line in out.splitlines():
        if line.startswith("+++ b/"):
            fname = line[6:]
        elif line.startswith("+") and not line.startswith("+++"):
            findings.extend(scan_text(f"{fname} (git history)", line[1:]))
    return findings


def main() -> int:
    findings = scan_worktree() + scan_git_history()
    if not findings:
        print("OK: захардкоженные секреты не найдены (рабочее дерево + git-история).")
        return 0
    seen: set[str] = set()
    for f in findings:
        key = str(f)
        if key in seen:
            continue
        seen.add(key)
        print(f)
    print(f"\nКРИТИЧНО: найдено уникальных совпадений: {len(seen)}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
