"""Kaggle runner: executes notebook.ipynb top to bottom on the Kaggle GPU with nbclient and saves the
executed notebook (with all outputs) to /kaggle/working/notebook_executed.ipynb.
The notebook and data/elon_qa.json come from the attached private Kaggle dataset."""
import glob
import os
import shutil
import subprocess
import sys

RUN = "/kaggle/working/run"
os.makedirs(f"{RUN}/data", exist_ok=True)
shutil.copy(glob.glob("/kaggle/input/**/notebook.ipynb", recursive=True)[0], f"{RUN}/notebook.ipynb")
shutil.copy(glob.glob("/kaggle/input/**/elon_qa.json", recursive=True)[0], f"{RUN}/data/elon_qa.json")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nbclient", "nbformat", "ipykernel"], check=False)

import nbformat  # noqa: E402
from nbclient import NotebookClient  # noqa: E402

nb = nbformat.read(f"{RUN}/notebook.ipynb", as_version=4)
client = NotebookClient(nb, timeout=None, kernel_name="python3", allow_errors=False,
                        resources={"metadata": {"path": RUN}})
try:
    client.execute()
    print("NOTEBOOK FINISHED OK")
finally:
    nbformat.write(nb, "/kaggle/working/notebook_executed.ipynb")
    print("executed notebook saved")
