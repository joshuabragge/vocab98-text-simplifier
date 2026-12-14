"""Where the data and the Swift bridges live.

Data defaults to <repo>/data (git-ignored, filled by scripts/setup_data.sh);
set VOCAB98_DATA to use another folder.
"""

from __future__ import annotations

import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = pathlib.Path(os.environ.get("VOCAB98_DATA", ROOT / "data"))
APPLEFM = ROOT / "swift" / "applefm" / "applefm"
APPLETRANSLATE = ROOT / "swift" / "appletranslate" / "appletranslate"
