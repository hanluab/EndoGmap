"""EndoSLAM PnP / feature-guarded tracking, configured by POSE_STAGE."""

import os
from pathlib import Path
from runpy import run_path

_directory = Path(__file__).resolve().parent
_base = run_path(str(_directory / "endoslam_base.py"))["config"]
_configure = run_path(str(_directory.parent / "feature_tracking.py"))["feature_experiment"]
config = _configure(_base)

_feature = config["tracking"]["feature_pose"]
print(
    "[EndoSLAM feature] "
    f"POSE_STAGE={os.environ.get('POSE_STAGE', 'guarded')}; "
    f"enabled={_feature['enabled']}; "
    f"reprojection_loss={_feature['use_reprojection_loss']}; "
    f"candidate_gate={_feature['gate_candidates']}"
)
