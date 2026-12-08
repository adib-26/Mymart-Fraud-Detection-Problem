"""Execute a COPY of a notebook headless and report per-cell time and peak RSS.

Usage: python3 run_nb.py <src.ipynb> <out.ipynb> <working_dir> [kernel]
The source notebook is never modified.
"""
import sys
import time
from datetime import datetime

import nbformat
from nbclient import NotebookClient

src, out, workdir = sys.argv[1], sys.argv[2], sys.argv[3]
kernel = sys.argv[4] if len(sys.argv) > 4 else "python3.14"

nb = nbformat.read(src, as_version=4)
nb.cells.append(nbformat.v4.new_code_cell(
    "import resource, sys\n"
    "_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
    "print('PEAK_RSS_MB', round(_rss / (1024 * 1024 if sys.platform == 'darwin' else 1024), 1))"
))

client = NotebookClient(
    nb, timeout=2400, kernel_name=kernel,
    resources={"metadata": {"path": workdir}},
)
t0 = time.time()
try:
    client.execute()
finally:
    total = time.time() - t0
    nbformat.write(nb, out)


def parse(ts):
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


rows = []
for i, cell in enumerate(nb.cells):
    if cell.cell_type != "code":
        continue
    ex = cell.metadata.get("execution", {})
    a, b = ex.get("iopub.execute_input"), ex.get("shell.execute_reply")
    dur = (parse(b) - parse(a)).total_seconds() if a and b else float("nan")
    first = next((ln for ln in cell.source.splitlines() if ln.strip()), "")
    rows.append((i, dur, first[:75]))

for i, dur, first in sorted(rows, key=lambda r: -r[1]):
    print(f"cell {i:>2} {dur:8.2f}s  {first}")
print("TOTAL_WALL_S", round(total, 1))
for o in nb.cells[-1].get("outputs", []):
    if o.get("output_type") == "stream":
        print(o["text"].strip())
