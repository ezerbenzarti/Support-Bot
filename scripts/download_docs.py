"""Download the English Transformers docs (pinned release) with a sparse git clone."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from supportbot.config import ROOT, load_config  # noqa: E402

REPO = "https://github.com/huggingface/transformers.git"


def main() -> None:
    cfg = load_config()["corpus"]
    dest = ROOT / "data/raw/hf-transformers"
    if (ROOT / cfg["repo_dir"]).exists():
        print(f"Docs already present in {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                    "--branch", cfg["version"], REPO, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", "docs/source/en"], check=True)
    print(f"Downloaded Transformers {cfg['version']} docs to {dest}")


if __name__ == "__main__":
    main()
