from datetime import datetime
import json
import logging
import os
from pathlib import Path
import platform
from typing import Any

logger = logging.getLogger(__name__)

MAX_RECENT_PROJECTS = 12


def get_recent_projects_path() -> Path:
    """Return the OS-standard path for the ARIADNE recent projects index."""
    system = platform.system()
    if system == "Windows":
        base = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
        return base / "ARIADNE" / "recent_projects.json"
    if system == "Darwin":
        return Path.home() / "Library" / "Application Support" / "ARIADNE" / "recent_projects.json"
    base = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    return base / "ariadne" / "recent_projects.json"


def format_file_size(size_bytes: int) -> str:
    """Format a byte count into a compact human-readable string."""
    size = max(0, int(size_bytes))
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def format_last_opened(iso_ts: str) -> str:
    """Format an ISO timestamp for compact display in the recent projects list."""
    if not iso_ts:
        return "UNKNOWN"
    try:
        dt = datetime.fromisoformat(iso_ts)
        return dt.strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return str(iso_ts)[:16]


def load_recent_projects(max_items: int = MAX_RECENT_PROJECTS) -> list[dict[str, Any]]:
    """Load recent project entries from the OS app-data directory, filtering missing files."""
    index_path = get_recent_projects_path()
    try:
        if not index_path.is_file():
            return []
        with open(index_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError):
        logger.warning("Failed to read recent projects index at %s", index_path)
        return []

    if not isinstance(raw, list):
        return []

    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        raw_path = entry.get("path")
        if not raw_path:
            continue
        p = Path(raw_path)
        if not p.is_file():
            continue
        norm = str(p.resolve())
        if norm in seen:
            continue
        seen.add(norm)
        try:
            size_bytes = p.stat().st_size
        except OSError:
            size_bytes = int(entry.get("size_bytes") or 0)
        results.append({
            "path": norm,
            "filename": entry.get("filename") or p.name,
            "last_opened": entry.get("last_opened") or "",
            "size_bytes": size_bytes,
        })
        if len(results) >= max_items:
            break
    return results


def record_recent_project(project_path: str | Path, max_items: int = MAX_RECENT_PROJECTS) -> None:
    """Record a project .json path at the top of the recent projects index."""
    if not project_path:
        return
    try:
        resolved = Path(project_path).resolve()
    except OSError:
        return
    if not resolved.is_file():
        return

    index_path = get_recent_projects_path()
    existing: list[dict[str, Any]] = []
    try:
        if index_path.is_file():
            with open(index_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, list):
                existing = [e for e in raw if isinstance(e, dict)]
    except (OSError, json.JSONDecodeError):
        existing = []

    norm_str = str(resolved)
    filtered = [
        e for e in existing
        if e.get("path") and str(Path(e["path"]).resolve()) != norm_str
    ]
    try:
        size_bytes = resolved.stat().st_size
    except OSError:
        size_bytes = 0

    new_entry = {
        "path": norm_str,
        "filename": resolved.name,
        "last_opened": datetime.now().astimezone().isoformat(timespec="seconds"),
        "size_bytes": size_bytes,
    }
    updated = [new_entry] + filtered[: max_items - 1]

    try:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        with open(index_path, "w", encoding="utf-8") as f:
            json.dump(updated, f, indent=2)
    except OSError:
        logger.warning("Failed to write recent projects index at %s", index_path)


def _count_connected_exits(cells):
    if not isinstance(cells, list):
        return 0
    exit_coords = set()
    for y, row in enumerate(cells):
        if not isinstance(row, list):
            continue
        for x, val in enumerate(row):
            if val == 2:
                exit_coords.add((x, y))
    visited = set()
    groups = 0
    for start in exit_coords:
        if start in visited:
            continue
        groups += 1
        stack = [start]
        visited.add(start)
        while stack:
            cx, cy = stack.pop()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = (cx + dx, cy + dy)
                if nb in exit_coords and nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
    return groups


def extract_project_preview(project_path: str | Path) -> dict[str, Any] | None:
    """Read a project .json file and extract lightweight 2D schematic preview data."""
    p = Path(project_path)
    if not p.is_file():
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(data, dict):
        return None

    floors_raw = data.get("floors")
    if isinstance(floors_raw, dict):
        floors_list = list(floors_raw.values())
    elif isinstance(floors_raw, list):
        floors_list = floors_raw
    else:
        floors_list = []

    if not floors_list or not isinstance(floors_list[0], dict):
        legacy_cells = data.get("cells") if isinstance(data.get("cells"), list) else []
        return {
            "path": str(p),
            "filename": p.name,
            "floor_count": len(floors_list),
            "width": int(data.get("width", 0) or 0),
            "height": int(data.get("height", 0) or 0),
            "cells": legacy_cells,
            "exits": _count_connected_exits(legacy_cells),
            "stairs": 0,
            "evacuees": 0,
        }

    first_floor = floors_list[0]
    cells = first_floor.get("cells")
    if not isinstance(cells, list):
        cells = []

    height = int(first_floor.get("height") or len(cells) or 0)
    width = int(first_floor.get("width") or (len(cells[0]) if cells and isinstance(cells[0], list) else 0))

    exits = sum(_count_connected_exits(fl.get("cells")) for fl in floors_list if isinstance(fl, dict))
    stairs = 0
    evacuees = 0
    for row in cells:
        if not isinstance(row, list):
            continue
        for val in row:
            if val == 5:
                stairs += 1
            elif val == 3:
                evacuees += 1

    return {
        "path": str(p),
        "filename": p.name,
        "floor_count": len(floors_list),
        "width": width,
        "height": height,
        "cells": cells,
        "exits": exits,
        "stairs": stairs,
        "evacuees": evacuees,
    }
