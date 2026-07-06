"""Shared test fixtures.

Tests run against the synthetic fixture vertical with the mock LLM provider
and a throwaway database/memory dir, so the suite needs no network, no keys,
and leaves no state behind.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

SYNTHETIC_VERTICAL = REPO_ROOT / "verticals" / "synthetic"

os.environ.setdefault("CASCADE_LLM_PROVIDER", "mock")
os.environ.setdefault("CASCADE_VERTICAL_DIR", str(SYNTHETIC_VERTICAL))
os.environ.setdefault("CASCADE_AUTH", "0")
os.environ.setdefault("CASCADE_WEB_SEARCH", "0")
os.environ.setdefault("CASCADE_VOICE_LAYER", "0")
os.environ.setdefault("CASCADE_MEMORY", "0")
