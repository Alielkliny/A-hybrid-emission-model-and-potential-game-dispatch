"""Wait for stage 01, then run cohort selection and the dataset build (weather download)."""
import subprocess, sys, time
from pathlib import Path

PIPELINE = Path(__file__).resolve().parent
RESULT = PIPELINE.parent / "results" / "01_acquire.json"
while not RESULT.exists():
    time.sleep(30)
print("stage 01 complete; running 02 and 03", flush=True)
for stage in ("02_build_cohort.py", "03_build_dataset.py"):
    code = subprocess.run([sys.executable, str(PIPELINE / stage)], cwd=PIPELINE.parent).returncode
    if code:
        raise SystemExit(f"{stage} failed with exit code {code}")
print("DATASET REBUILT IN FULL: CEMS + dimension tables + weather + panel", flush=True)
