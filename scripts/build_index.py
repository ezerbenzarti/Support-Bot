"""Full offline pipeline: download docs (if needed) -> chunk -> embed + BM25 index."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from supportbot import index, ingest  # noqa: E402

if __name__ == "__main__":
    subprocess.run([sys.executable, str(ROOT / "scripts/download_docs.py")], check=True)
    ingest.main()
    index.build()
