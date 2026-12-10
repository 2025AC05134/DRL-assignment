"""Execution-context helpers shared by both assignment notebooks.

The assignment requires every notebook to print, at the very top, the execution
timestamp, the Virtual Machine ID, the team number, the random seed and the
environment configuration. These helpers do that in one place (DRY) and also
persist the information as JSON so the PDF reports can quote it verbatim
instead of re-typing (or worse, inventing) it.

Standard-library only at import time, so the header cell can run first,
before the prerequisites are installed.
"""
from __future__ import annotations

import json
import os
import platform
import random
import socket
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Mapping

from common.config import TEAM_NUMBER

#: Files that hold a stable machine identifier on Linux VMs (Prayogshala is Linux).
_MACHINE_ID_FILES = ("/etc/machine-id", "/var/lib/dbus/machine-id")


def set_global_seeds(seed: int) -> None:
    """Seed Python's and NumPy's global generators, exactly as the assignment asks."""
    import numpy as np  # local import: keeps this module importable before installation

    random.seed(seed)
    np.random.seed(seed)


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed yet (see Section 0)"


def virtual_machine_id() -> str:
    """Return the best available identifier of the machine running the notebook.

    Priority: an explicit ``PRAYOGSHALA_VM_ID``/``VM_ID`` environment variable,
    then the Linux machine-id, then the hostname. Nothing is ever fabricated:
    if we are not on Prayogshala, the local hostname is what gets printed.
    """
    for variable in ("PRAYOGSHALA_VM_ID", "VM_ID"):
        if os.environ.get(variable):
            return os.environ[variable]
    for path in _MACHINE_ID_FILES:
        try:
            machine_id = Path(path).read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if machine_id:
            return f"{socket.gethostname()} / machine-id {machine_id}"
    return f"{socket.gethostname()} (no Linux machine-id found)"


def print_execution_header(
    part_name: str,
    seed: int,
    configuration: Mapping[str, Any],
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Print the mandatory execution header and optionally save it as JSON."""
    context = {
        "part": part_name,
        "execution_timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "virtual_machine_id": virtual_machine_id(),
        "hostname": socket.gethostname(),
        "team_number": TEAM_NUMBER,
        "random_seed": seed,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy_version": _package_version("numpy"),
        "configuration": dict(configuration),
    }
    print("=" * 72)
    print(f"BITS WILP | Deep Reinforcement Learning | Lab Assignment 1 | {part_name}")
    print("=" * 72)
    for key in ("execution_timestamp", "virtual_machine_id", "team_number",
                "random_seed", "python_version", "platform"):
        print(f"{key.replace('_', ' ').title():<22}: {context[key]}")
    print("Environment configuration:")
    for key, value in configuration.items():
        print(f"    {key:<40}: {value}")
    print("=" * 72)
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(context, indent=2, default=str), encoding="utf-8")
    return context
