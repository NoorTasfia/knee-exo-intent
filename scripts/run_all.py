"""Run the whole Project D pipeline on a fresh machine (e.g. the lab PC).

Usage (from the D-locomotion-intent folder):
    uv run python scripts/run_all.py                 # download missing data, then execute notebooks 01-06
    uv run python scripts/run_all.py --skip-download # data/enabl3s/ already copied over
    uv run python scripts/run_all.py 04 05           # only these notebooks

Each notebook is executed in place, so its outputs and the figures in results/ are updated.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = sorted((ROOT / "notebooks").glob("0*.ipynb"))
STALE = [ROOT / "data" / "cache" / "knee_reference.npz"]  # averaged over whichever subjects existed when built


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("only", nargs="*", help="notebook prefixes to run, e.g. 03 05")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    if not args.skip_download:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "download_enabl3s.py"), "--all"], check=True)
    for p in STALE:
        p.unlink(missing_ok=True)

    todo = [nb for nb in NOTEBOOKS if not args.only or nb.name[:2] in args.only]
    for nb in todo:
        print(f"\n=== {nb.name}", flush=True)
        t = time.time()
        subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                        "--ExecutePreprocessor.timeout=-1", nb.name], cwd=nb.parent, check=True)
        print(f"    done in {(time.time() - t) / 60:.1f} min", flush=True)
    print("\nAll done. Results are in results/; commit the notebooks and results.")


if __name__ == "__main__":
    main()
