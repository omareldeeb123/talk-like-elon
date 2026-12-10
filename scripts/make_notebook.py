"""Convert scripts/notebook_src.py ("# %%" cell markers) into an unexecuted notebook.ipynb."""
import re
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / "scripts" / "notebook_src.py").read_text()
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "notebook.ipynb"

cells = []
for block in re.split(r"^# %%", src, flags=re.M)[1:]:
    header, _, body = block.partition("\n")
    body = body.strip("\n")
    if header.strip() == "[markdown]":
        text = "\n".join(re.sub(r"^# ?", "", line) for line in body.splitlines())
        cells.append(nbformat.v4.new_markdown_cell(text))
    else:
        cells.append(nbformat.v4.new_code_cell(body))

nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nbformat.write(nb, out)
print(f"wrote {out} with {len(cells)} cells")
