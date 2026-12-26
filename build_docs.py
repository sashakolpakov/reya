"""Build the Sphinx report using the current Python environment."""

from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    output = root / "docs" / "_build" / "html"
    subprocess.run(
        [sys.executable, "-m", "sphinx", "-W", "--keep-going", "-b", "html",
         str(root / "docs"), str(output)],
        cwd=root,
        check=True,
    )
    print((output / "index.html").as_uri())
