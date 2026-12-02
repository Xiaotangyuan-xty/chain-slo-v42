"""Run deployed pure-CPU contract tests and bind driver startup to their actual result."""
from pathlib import Path
import subprocess
import sys

from prepare_remote import dump, sha


def main():
    study = Path(__file__).resolve().parent
    log = study / 'CPU_QUALIFICATION.log'
    result = subprocess.run([sys.executable, '-m', 'unittest', '-v', 'test_runtime.py'],
                            cwd=study, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
    log.write_text(result.stdout)
    sources = {path.name: sha(path) for path in sorted(study.glob('*.py'))}
    receipt = {'gate': 'PASS' if result.returncode == 0 else 'FAIL',
               'returncode': result.returncode, 'sources': sources,
               'command': [sys.executable, '-m', 'unittest', '-v', 'test_runtime.py'],
               'GPU_accessed': False, 'SSH_used': False, 'log': str(log)}
    dump(study / 'CPU_QUALIFICATION.json', receipt)
    print(result.stdout)
    if result.returncode:
        raise SystemExit(result.returncode)
    return receipt


if __name__ == '__main__':
    main()
