"""Validate the English notebooks shipped with the project."""
from pathlib import Path
import nbformat
for path in sorted(Path("notebooks").glob("*.ipynb")):
    nbformat.validate(nbformat.read(path, as_version=4))
    print(path)
