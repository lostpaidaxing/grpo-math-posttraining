"""Build the upload bundle using the project file list."""

from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).resolve().parents[2] / "src/pack_for_cloud.py"), run_name="__main__"
    )
