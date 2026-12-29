"""
scripts/run_and_log.py - run any project script and keep its complete output as evidence.
Usage (project root):  python scripts/run_and_log.py scripts/01_load_check.py
Writes reports/audit/<script name>.txt with a header: time, exit code, git commit, library versions.
The header records the CODE state (git status ignoring reports/) taken BEFORE the script runs.
Commit your script first, so the header says "clean".
"""
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "audit"


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:
        return "unknown"


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python scripts/run_and_log.py scripts/<name>.py")
    script = (ROOT / sys.argv[1]).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    changed = git("status", "--porcelain", "--", ".", ":(exclude)reports")        # code state before the run
    state = "clean" if not changed else "DIRTY: " + "; ".join(l.strip() for l in changed.splitlines()[:5])
    commit = git("rev-parse", "--short", "HEAD")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run([sys.executable, str(script)], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", env=env)
    text = proc.stdout + (("\n[stderr]\n" + proc.stderr) if proc.stderr.strip() else "")
    import numpy
    import pandas
    header = (f"# script: {script.name}\n# run at: {datetime.now().isoformat(timespec='seconds')}\n"
              f"# exit code: {proc.returncode}\n# git commit: {commit} ({state})\n"
              f"# python {platform.python_version()}, numpy {numpy.__version__}, pandas {pandas.__version__}, "
              f"{platform.platform()}\n\n")
    target = OUT / f"{script.stem}.txt"
    target.write_text(header + text, encoding="utf-8")
    print(text)
    print(f"[evidence saved] {target.relative_to(ROOT)}")
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()