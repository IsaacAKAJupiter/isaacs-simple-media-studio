"""Start the studio from any folder: python start.py"""

import os
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":  # the tracking process imports this file too
    folder = Path(__file__).resolve().parent
    os.chdir(folder)
    sys.path.insert(0, str(folder))
    os.environ["PYTHONPATH"] = str(folder)
    runpy.run_module("server", run_name="__main__")
