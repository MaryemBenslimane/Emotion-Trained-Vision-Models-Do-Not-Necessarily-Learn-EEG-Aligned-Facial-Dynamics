"""Path resolution for the EEG-RSA pipeline.

Loads ``configs/paths.yaml`` relative to the repository root (detected as the
directory that contains a ``configs/`` subdirectory). All paths are exposed as
``pathlib.Path`` objects. Set the environment variable ``EEG_RSA_DATA_ROOT`` to
override the base directory for data/results paths.

Usage
-----
::

    from src.utils.paths import get_paths
    p = get_paths()
    eeg_files = sorted(p.eeg_rdm_dir.glob("*_windowed_rdms.npy"))
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml


def _find_repo_root(start: Path) -> Path:
    """Walk upward from *start* until a directory with configs/ is found."""
    current = start.resolve()
    for _ in range(10):
        if (current / "configs").is_dir() and (current / "configs" / "paths.yaml").exists():
            return current
        parent = current.parent
        if parent == current:
            break
        current = parent
    raise FileNotFoundError(
        f"Could not locate repository root (configs/paths.yaml) "
        f"starting from {start}. Run scripts from the repository root "
        f"or set PYTHONPATH appropriately."
    )


@dataclass
class Paths:
    """Namespace of resolved Path objects for the EEG-RSA pipeline."""

    repo_root: Path

    # Data
    data_dir: Path
    eeg_dir: Path
    eeg_rdm_dir: Path
    video_dir: Path
    hdf5_dir: Path

    # Models
    model_checkpoint_dir: Path

    # Results
    activation_dir: Path
    model_rdm_dir: Path
    rsa_dir: Path
    table_dir: Path
    figure_dir: Path

    def makedirs(self, exist_ok: bool = True) -> None:
        """Create all output directories."""
        for field in [
            self.model_checkpoint_dir,
            self.activation_dir,
            self.model_rdm_dir,
            self.rsa_dir,
            self.table_dir,
            self.figure_dir,
        ]:
            field.mkdir(parents=True, exist_ok=exist_ok)


def get_paths(config_path: Optional[Path] = None) -> Paths:
    """Load ``configs/paths.yaml`` and return a :class:`Paths` namespace.

    Parameters
    ----------
    config_path:
        Explicit path to ``paths.yaml``. When ``None``, the file is located by
        searching upward from this source file for the repository root.

    Returns
    -------
    Paths
        All paths resolved to absolute ``pathlib.Path`` objects. If the
        environment variable ``EEG_RSA_DATA_ROOT`` is set, relative ``data_*``
        and ``results`` entries are resolved under that directory; otherwise
        they are resolved relative to the repository root.
    """
    if config_path is None:
        repo_root = _find_repo_root(Path(__file__).parent)
        config_path = repo_root / "configs" / "paths.yaml"
    else:
        config_path = Path(config_path).resolve()
        repo_root = config_path.parent.parent  # configs/ -> repo root

    with config_path.open() as fh:
        cfg = yaml.safe_load(fh)

    path_cfg: dict = cfg["paths"]

    # Honour optional override for the data root
    data_root_env = os.environ.get("EEG_RSA_DATA_ROOT")
    base = Path(data_root_env) if data_root_env else repo_root

    def _p(key: str) -> Path:
        return (base / path_cfg[key]).resolve()

    return Paths(
        repo_root=repo_root,
        data_dir=_p("data_dir"),
        eeg_dir=_p("eeg_dir"),
        eeg_rdm_dir=_p("eeg_rdm_dir"),
        video_dir=_p("video_dir"),
        hdf5_dir=_p("hdf5_dir"),
        model_checkpoint_dir=(repo_root / path_cfg["model_checkpoint_dir"]).resolve(),
        activation_dir=_p("activation_dir"),
        model_rdm_dir=_p("model_rdm_dir"),
        rsa_dir=_p("rsa_dir"),
        table_dir=_p("table_dir"),
        figure_dir=_p("figure_dir"),
    )
