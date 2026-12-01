"""Rebuild the registered cold-start reference figures and a source manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", required=True, type=Path)
    args = ap.parse_args()
    output = args.output_dir.resolve()
    if output.is_relative_to(ROOT):
        ap.error("choose an output directory outside the repository")
    if output.exists() and any(output.iterdir()):
        ap.error("choose an empty output directory to preserve previous releases")
    subprocess.run([sys.executable, str(ROOT / "reporting/catalog.py"), "--check"], check=True)
    source = ROOT / "pipeline/single_farm/results/kp_coldstart_grid_20261201"
    script = ROOT / "pipeline/single_farm/code/scripts_24h/reproduce_figures.py"
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(script), "--data-dir", str(source),
                    "--output-dir", str(output)], check=True)
    inputs = [source / "wind_results.csv", source / "power_common_key_results.csv", script]
    manifest = {
        "scope": "existing K&P 1h/4h reference figures; no new scoring or training",
        "inputs": {str(p.relative_to(ROOT)): sha(p) for p in inputs},
        "outputs": {p.name: sha(p) for p in sorted(output.glob("*.png"))},
        "visual_review": "pending: inspect exported figures before publishing",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Reference figures and manifest: {output}")


if __name__ == "__main__":
    main()
