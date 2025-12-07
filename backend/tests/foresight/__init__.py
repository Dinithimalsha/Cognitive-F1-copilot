"""Test suite initialization for foresight module."""

import sys
from pathlib import Path

# Add src to path for imports
backend_path = Path(__file__).parent.parent.parent
sys.path.insert(0, str(backend_path))
