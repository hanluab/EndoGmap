"""C3VD feature-pose initialization and guarded rendering refinement."""

from pathlib import Path
from runpy import run_path

_directory = Path(__file__).resolve().parent
_base = run_path(str(_directory / 'stereomis_base.py'))['config']
_configure = run_path(str(_directory.parent / 'feature_tracking.py'))['feature_experiment']
config = _configure(_base)
