"""Stable roots shared by all commands.

CODE_ROOT holds source, schema and pinned third-party code.
ROOT holds data, artifacts, reports and configuration. It equals CODE_ROOT unless
FOODYREC_ROOT is set; tests use that to run the real CLI against an isolated
temporary workspace without touching research data.
"""
import os
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ['FOODYREC_ROOT']).resolve() if os.environ.get('FOODYREC_ROOT') else CODE_ROOT
