"""Post-process the executed notebook before submission.
- removes stderr streams (library warnings print local install paths)
- sets the standard python3 kernelspec so it opens on any Jupyter
Uso: python scripts/clean_notebook.py notebooks/final_assignment.ipynb
"""
import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "notebooks/final_assignment.ipynb"
nb = json.load(open(path, encoding="utf8"))
removed = 0
for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue
    keep = [o for o in cell["outputs"] if not (o["output_type"] == "stream" and o.get("name") == "stderr")]
    removed += len(cell["outputs"]) - len(keep)
    cell["outputs"] = keep
nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
json.dump(nb, open(path, "w", encoding="utf8"), ensure_ascii=False, indent=1)
print(f"removed {removed} stderr outputs from {path}")
