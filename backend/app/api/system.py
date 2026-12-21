"""Local workstation system helpers (native OS folder picker)."""

from __future__ import annotations

import asyncio
import logging
import shutil
import subprocess
import sys

from fastapi import APIRouter
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/system", tags=["system"])


class FolderPickResponse(BaseModel):
    """Result of an interactive native OS folder picker dialog."""

    path: str | None = None


def _build_windows_picker_command() -> list[str]:
    """Build a PowerShell STA command invoking System.Windows.Forms.FolderBrowserDialog."""
    ps_script = (
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "Add-Type -AssemblyName System.Windows.Forms; "
        "[System.Windows.Forms.Application]::EnableVisualStyles(); "
        "$owner = New-Object System.Windows.Forms.Form; "
        "$owner.TopMost = $true; "
        "$owner.StartPosition = 'CenterScreen'; "
        "$owner.ShowInTaskbar = $false; "
        "$owner.Opacity = 0; "
        "$dialog = New-Object System.Windows.Forms.FolderBrowserDialog; "
        "$dialog.Description = 'Select Read-Only Target Evidence Folder'; "
        "$dialog.ShowNewFolderButton = $false; "
        "$result = $dialog.ShowDialog($owner); "
        "$owner.Dispose(); "
        "if ($result -eq [System.Windows.Forms.DialogResult]::OK -and "
        "-not [string]::IsNullOrWhiteSpace($dialog.SelectedPath)) { "
        "[Console]::Write($dialog.SelectedPath) }"
    )
    executable = shutil.which("powershell.exe") or shutil.which("powershell") or "powershell.exe"
    return [
        executable,
        "-NoProfile",
        "-NonInteractive",
        "-STA",
        "-Command",
        ps_script,
    ]


def _build_unix_picker_command() -> list[str]:
    """Build a short-lived Python tkinter folder picker command for non-Windows hosts."""
    py_script = (
        "import sys; "
        "import tkinter as tk; "
        "from tkinter import filedialog; "
        "root = tk.Tk(); "
        "root.withdraw(); "
        "root.attributes('-topmost', True); "
        "selected = filedialog.askdirectory("
        "title='Select Read-Only Target Evidence Folder', mustexist=True); "
        "root.destroy(); "
        "sys.stdout.write(selected or '')"
    )
    return [sys.executable, "-c", py_script]


def _run_picker_subprocess(
    cmd: list[str],
    timeout_sec: float = 180.0,
) -> subprocess.CompletedProcess[str]:
    """Run the folder picker dialog in an isolated short-lived subprocess."""
    kwargs: dict[str, object] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout_sec,
        "check": False,
    }
    if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    return subprocess.run(cmd, **kwargs)  # type: ignore[call-overload]


def pick_folder_dialog(timeout_sec: float = 180.0) -> str | None:
    """Invoke a native folder browser dialog safely without blocking FastAPI's event loop."""
    cmd = (
        _build_windows_picker_command()
        if sys.platform == "win32"
        else _build_unix_picker_command()
    )
    try:
        completed = _run_picker_subprocess(cmd, timeout_sec=timeout_sec)
    except subprocess.TimeoutExpired:
        logger.warning("Native folder picker dialog timed out after %.1fs.", timeout_sec)
        return None
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        logger.warning("Native folder picker unavailable in current environment: %s", exc)
        return None

    if completed.returncode != 0:
        stderr_preview = (completed.stderr or "").strip().splitlines()
        logger.debug(
            "Native folder picker exited with code %s (%s)",
            completed.returncode,
            stderr_preview[0] if stderr_preview else "no stderr",
        )
        return None

    selected = (completed.stdout or "").strip()
    return selected or None


@router.post("/pick-folder", response_model=FolderPickResponse)
async def pick_folder() -> FolderPickResponse:
    """Open a native OS folder selection dialog and return the chosen path or null."""
    selected = await asyncio.to_thread(pick_folder_dialog)
    return FolderPickResponse(path=selected)
