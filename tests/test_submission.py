"""Checks on the files that are handed in (no data needed)."""
from common import BASE


def test_submitted_notebook_is_executed_without_errors():
    """Guards against shipping a notebook whose execution silently failed (no outputs)."""
    import ast
    import json
    nb = json.loads((BASE / "submissions/MarioMarroquin.ipynb").read_text(encoding="utf8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for c in code:
        ast.parse("".join(c["source"]))
    assert all(c.get("execution_count") is not None for c in code), "notebook was not executed"
    assert not any(o["output_type"] == "error" for c in code for o in c["outputs"])
    assert nb["metadata"]["kernelspec"]["name"] == "python3"
