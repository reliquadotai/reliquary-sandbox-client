"""Session-wide test settings: the bridge tests start scoring processes unprivileged."""

import os
import sys

os.environ.setdefault("RELIQUARY_SCORING_UNPRIVILEGED_OK", "1")
os.environ.setdefault("RELIQUARY_SCORING_PYTHON", sys.executable)
