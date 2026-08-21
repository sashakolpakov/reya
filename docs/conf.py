from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

project = "REYA"
author = "Alexander Kolpakov"
release = "0.1.0"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build"]
html_theme = "furo"
html_static_path = ["_static"]
html_title = "REYA reproducibility report"
autodoc_typehints = "description"
nitpicky = True
nitpick_ignore = [("py:class", "numpy.ndarray")]
myst_enable_extensions = ["dollarmath", "colon_fence"]
