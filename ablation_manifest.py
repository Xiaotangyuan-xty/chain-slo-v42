from pathlib import Path
import hashlib
import subprocess

root = Path(__file__).resolve().parent
files = [p for d in ("harness", "programs", "calibration")
         for p in (root / d).rglob("*.py") if not p.name.startswith("._")]
files += list((root / "calibration/profiles").glob("*.json"))
files += list(root.glob("*.sbatch")) + list((root / "calibration").glob("*.sbatch"))
files += [root / p for p in (
    "crossover.sh", "prepare.sh", "run.sh", "verify.py", "gate.py", "summary.py", "ablation_run.sh",
    "ablation_array.sh", "ablation_verify.py", "ablation_summary.py", "ablation_manifest.py",
    "ablation_analyze.py", "ablation_queue_bench.py", "ablation_restore_bench.py", "formal_pair.py",
    "rescue_probe.py", "rescue_validate.py", "formal_summary.py", "audit_native_pair.py",
    "formal_six.py", "six_summary.py", "test_formal_six.py",
)]
for path in files:
    if path.suffix == ".py":
        compile(path.read_text(), str(path), "exec")
for path in root.rglob("*"):
    if path.is_file() and path.suffix in (".sh", ".sbatch") and not path.name.startswith("._"):
        subprocess.run(["bash", "-n", str(path)], check=True)
study = Path("/mnt/nvme1/xty/studies/mixed_llm_v1_20261216")
files += [study / f"cases_wf20fixed/mix771_r{r}p0/WORKLOAD.json" for r in (6, 8)]
files += [study / "assets/OURS1_FIT_MODEL_MIXED_V1.json"]
lines = []
for path in files:
    relative = path.relative_to(root) if path.is_relative_to(root) else path
    lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {relative}\n")
(root / "sources.sha256").write_text("".join(lines))
print("HASHED", len(files))
