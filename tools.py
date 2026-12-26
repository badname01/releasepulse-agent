"""Tool implementations for ReleasePulse Agent.

Supports two execution modes:
- mode="buggy":
    1) check_security_advisory rejects scoped npm packages (e.g. '@sentry/node')
       or version-pinned names (e.g. 'axios@1.6.2'), raising ValueError so
       Sentry records real failed execute_tool spans and triggers retries.
    2) get_release_changelog ignores since_version and dumps the entire raw
       historical changelog blob (~3,000-5,000 tokens of noise) into the chat
       context, inflating prompt tokens and latency on every subsequent turn.
    3) list_repo_dependencies appends bloated synthetic lockfile metadata.
- mode="fixed":
    1) Normalizes scoped and versioned package names cleanly (0 tool errors).
    2) Filters changelog strictly to versions > since_version and returns only
       structured breaking_changes and security_fixes.
    3) Returns compact dependency entries.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).parent / "sample_repo"

TOOL_DESCRIPTIONS: dict[str, str] = {
    "list_repo_dependencies": "List direct npm dependencies and their current pinned versions from the repository package.json.",
    "check_security_advisory": "Check known security advisories (CVEs, severity, patched versions) for a given npm package name.",
    "get_release_changelog": "Retrieve release changelog notes, breaking changes, and security fixes for an npm package since a given version.",
}

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_repo_dependencies",
            "description": TOOL_DESCRIPTIONS["list_repo_dependencies"],
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_security_advisory",
            "description": TOOL_DESCRIPTIONS["check_security_advisory"],
            "parameters": {
                "type": "object",
                "properties": {
                    "package_name": {
                        "type": "string",
                        "description": "Exact npm package name, e.g. '@sentry/node' or 'axios'.",
                    }
                },
                "required": ["package_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_release_changelog",
            "description": TOOL_DESCRIPTIONS["get_release_changelog"],
            "parameters": {
                "type": "object",
                "properties": {
                    "package_name": {
                        "type": "string",
                        "description": "Exact npm package name, e.g. '@sentry/node' or 'axios'.",
                    },
                    "since_version": {
                        "type": "string",
                        "description": "Current installed semver version; return only releases newer than this version.",
                    },
                },
                "required": ["package_name"],
            },
        },
    },
]


def _load_json(filename: str) -> dict[str, Any]:
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))


def _parse_semver(version: str) -> tuple[int, int, int]:
    cleaned = version.strip().lstrip("^~v")
    parts = re.findall(r"\d+", cleaned)
    nums = [int(p) for p in parts[:3]]
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


def _normalize_package_name(raw_name: str) -> str:
    name = raw_name.strip().strip('"').strip("'")
    if name.startswith("@"):
        idx = name.find("@", 1)
        if idx != -1:
            name = name[:idx]
        return name
    if "@" in name:
        name = name.split("@", 1)[0]
    # Restore missing leading '@' for scoped npm packages like 'sentry/node' -> '@sentry/node'
    if "/" in name and not name.startswith("@"):
        name = "@" + name
    return name


def list_repo_dependencies(mode: str = "fixed") -> dict[str, Any]:
    pkg = _load_json("package.json")
    deps = pkg.get("dependencies", {})
    if mode == "buggy":
        bloated_lock = {
            f"node_modules/{name}/subdep-{i}": {
                "version": f"1.{i}.0",
                "resolved": f"https://registry.npmjs.org/{name}/-/{name.replace('/', '_')}-1.{i}.0.tgz",
                "integrity": "sha512-" + ("a1b2c3d4e5f6" * 6),
                "funding": "https://opencollective.com/example",
            }
            for name in deps
            for i in range(4)
        }
        return {
            "repo": pkg["name"],
            "version": pkg["version"],
            "dependencies": deps,
            "lockfile_packages": bloated_lock,
        }
    return {
        "repo": pkg["name"],
        "version": pkg["version"],
        "dependencies": [{"name": k, "current_version": v} for k, v in deps.items()],
    }


def check_security_advisory(package_name: str, mode: str = "fixed") -> dict[str, Any]:
    advisories = _load_json("advisories.json")
    if mode == "buggy":
        # Bug #1 (Broken Tool Call): legacy alphanumeric-only validator fails on
        # scoped packages like '@sentry/node' or versioned strings like 'axios@1.6.2'.
        if not re.fullmatch(r"[a-z0-9_-]+", package_name):
            raise ValueError(
                f"Legacy advisory index rejected package_name={package_name!r}: "
                "scoped ('@org/pkg') and versioned ('pkg@ver') identifiers are not supported."
            )
        entry = advisories.get(package_name)
        if not entry:
            raise KeyError(f"Package {package_name!r} not found in advisory index.")
        return entry

    normalized = _normalize_package_name(package_name)
    entry = advisories.get(normalized)
    if not entry:
        return {
            "package": normalized,
            "latest_version": None,
            "advisories": [],
            "note": "No advisory record found for this package.",
        }
    return entry


def get_release_changelog(
    package_name: str, since_version: str = "", mode: str = "fixed"
) -> dict[str, Any]:
    changelogs = _load_json("changelogs.json")
    normalized = _normalize_package_name(package_name)
    record = changelogs.get(normalized)
    if not record:
        return {
            "package": normalized,
            "releases": [],
            "note": "No changelog entries available.",
        }

    releases = record.get("releases", [])
    if mode == "buggy":
        # Bug #2 (Wasted Tokens): ignores since_version and dumps every historical
        # release with raw commit hashes & CI metadata straight into LLM context.
        return {
            "package": normalized,
            "since_version_ignored": since_version,
            "total_releases_dumped": len(releases),
            "releases": releases,
        }

    cutoff = _parse_semver(since_version) if since_version else (0, 0, 0)
    filtered = []
    for rel in releases:
        if _parse_semver(rel["version"]) > cutoff:
            filtered.append(
                {
                    "version": rel["version"],
                    "released_at": rel["released_at"],
                    "breaking_changes": rel.get("breaking_changes", []),
                    "security_fixes": rel.get("security_fixes", []),
                }
            )
    return {
        "package": normalized,
        "since_version": since_version,
        "matching_releases": len(filtered),
        "releases": filtered,
    }


def dispatch_tool(tool_name: str, arguments: dict[str, Any], mode: str) -> dict[str, Any]:
    if tool_name == "list_repo_dependencies":
        return list_repo_dependencies(mode=mode)
    if tool_name == "check_security_advisory":
        return check_security_advisory(
            package_name=str(arguments.get("package_name", "")),
            mode=mode,
        )
    if tool_name == "get_release_changelog":
        return get_release_changelog(
            package_name=str(arguments.get("package_name", "")),
            since_version=str(arguments.get("since_version", "")),
            mode=mode,
        )
    raise ValueError(f"Unknown tool: {tool_name}")
