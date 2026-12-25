from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DAYS = sorted((ROOT / "Week-01").glob("Day-*/main.py")) + sorted((ROOT / "Week-02").glob("Day-*/main.py")) + sorted((ROOT / "Week-03").glob("Day-*/main.py"))

failed = []
for script in DAYS:
    print(f"\\n{'=' * 72}\\nRUNNING {script.relative_to(ROOT)}\\n{'=' * 72}")
    result = subprocess.run([sys.executable, str(script)], cwd=ROOT)
    if result.returncode:
        failed.append(str(script.relative_to(ROOT)))

if failed:
    print("\\nFailed scripts:")
    print("\\n".join(failed))
    raise SystemExit(1)
print(f"\\nAll {len(DAYS)} day scripts completed successfully.")
