"""Writes commands the way the person at this computer types them, so that they can be copied."""

import os
import re
import shlex
import shutil
import sys
from pathlib import Path

WINDOWS = os.name == "nt"


def program() -> str:
    """How to start this program: sight while the .venv is active, or else the way it was started now."""
    as_module = Path(sys.argv[0]).name == "__main__.py"
    name, path = ("python", Path(sys.executable)) if as_module else ("sight", Path(sys.argv[0]).absolute())
    # Somewhere else there may be another program with the same name, so the folder has to match too.
    found = shutil.which(name)
    if not found or Path(found).absolute().parent != path.parent:
        here = Path.cwd()
        name = quoted(str(path.relative_to(here) if path.is_relative_to(here) else path))
        if WINDOWS and name.startswith("'"):
            name = f"& {name}"  # or PowerShell takes it for a piece of text
    return f"{name} -m bostonbysight" if as_module else name


def quoted(text: str) -> str:
    if not WINDOWS:
        return shlex.quote(text)
    return text if re.fullmatch(r"[\w.:/\\-]+", text) else "'" + text.replace("'", "''") + "'"


def open_env_file() -> str:
    """The commands that open the file for the token. An .env that is already there is never replaced."""
    copy, edit = ("Copy-Item", "notepad") if WINDOWS else ("cp", "nano")
    return f"{edit} .env" if Path(".env").exists() else f"{copy} .env.example .env\n  {edit} .env"
