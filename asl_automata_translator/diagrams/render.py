"""DOT -> PNG/SVG. Uses the Graphviz `dot` program; falls back to a NetworkX/Matplotlib
drawing (rougher) if Graphviz is not installed."""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional


def graphviz_available() -> bool:
    return shutil.which("dot") is not None


def dot_to_bytes(dot: str, fmt: str = "png", dpi: int = 110) -> bytes:
    if not graphviz_available():
        raise RuntimeError("Graphviz 'dot' not found. Install Graphviz (https://graphviz.org/download/) and add it to PATH.")
    cmd = ["dot", f"-T{fmt}"] + ([f"-Gdpi={dpi}"] if fmt == "png" else [])
    return subprocess.run(cmd, input=dot.encode("utf-8"), capture_output=True, check=True, timeout=30).stdout


def render(dot: str, base: Path, formats=("png", "svg")) -> list:
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    base.with_suffix(".dot").write_text(dot, encoding="utf-8")
    written = [base.with_suffix(".dot")]
    if graphviz_available():
        for fmt in formats:
            p = base.with_suffix("." + fmt)
            p.write_bytes(dot_to_bytes(dot, fmt))
            written.append(p)
    else:
        written.append(_fallback_png(dot, base.with_suffix(".png")))
    return written


def _fallback_png(dot: str, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx
    g = nx.MultiDiGraph()
    for m in re.finditer(r'"([^"]+)" -> "([^"]+)" \[label="([^"]*)"\]', dot):
        g.add_edge(m.group(1), m.group(2), label=m.group(3).replace("\\n", "\n"))
    fig, ax = plt.subplots(figsize=(10, 7))
    pos = nx.spring_layout(g, seed=1)
    nx.draw_networkx(g, pos, ax=ax, node_color="#cfe8ff", node_size=1400, font_size=8)
    nx.draw_networkx_edge_labels(g, pos, {(u, v): d["label"] for u, v, d in g.edges(data=True)}, font_size=6, ax=ax)
    ax.axis("off"); fig.savefig(path, dpi=130); plt.close(fig)
    return path
