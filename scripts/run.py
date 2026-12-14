"""Run from any working directory: python /path/to/project/scripts/run.py ..."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from course_main import execute

if __name__ == "__main__":
    execute()
