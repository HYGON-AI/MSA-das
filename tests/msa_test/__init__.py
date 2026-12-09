"""MSA test suite."""
import sys
from pathlib import Path

_DIR = Path(__file__).resolve().parent
for _path in (_DIR, _DIR.parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
