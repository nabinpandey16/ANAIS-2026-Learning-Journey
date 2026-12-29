"""Execute each notebook's Python cells in an isolated Python process.
This tests standard Python code and generated figures without requiring Jupyter.
No notebook output is embedded. For UI verification, open in Colab/Jupyter.
"""
from pathlib import Path
import json, os, subprocess, sys, tempfile

root = Path(__file__).resolve().parent.parent
notebooks = sorted((root / "Day-01" / "notebooks").glob("*.ipynb"))
for path in notebooks:
    notebook = json.loads(path.read_text())
    assert notebook["nbformat"] == 4
    cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    script = "\n\n".join("".join(c["source"]) for c in cells)
    env = dict(os.environ, MPLBACKEND="Agg")
    print(f"\n{path.name}: {len(cells)} code cells", flush=True)
    with tempfile.TemporaryDirectory() as temp:
        runner = Path(temp) / "execute.py"
        runner.write_text(script)
        subprocess.run([sys.executable, str(runner)], cwd=path.parent, env=env, check=True)
    print("PASS", flush=True)
print(f"\nAll {len(notebooks)} notebooks passed.")
