#!/usr/bin/env python3
"""Install the audited A5-D files only over the exact expected A5 sources."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import os

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path.cwd())
    p.add_argument('--check', action='store_true', help='preflight only; do not write')
    args = p.parse_args()
    root = args.root.resolve()
    expected = json.loads((HERE / 'expected_before.json').read_text())
    errors = []
    for name, sha in expected.items():
        path = root / name
        actual = digest(path) if path.is_file() else 'MISSING'
        print(f'{name}: {actual}')
        if actual != sha:
            errors.append(f'{name}: expected {sha}, got {actual}')
    for name in ('track_a_tools/run_a5.sh', 'data_progress.py', 'validation_reference.py'):
        if not (root / name).is_file():
            errors.append(f'missing {name}')
    paths = {'model.py': 'model.py', 'train.py': 'train.py',
             'run_a5d.sh': 'track_a_tools/run_a5d.sh', 'mtp_schedule.py': 'mtp_schedule.py',
             'test_mtp_dynamic.py': 'tests/test_mtp_dynamic.py',
             'check_a5d_run.py': 'track_a_tools/check_a5d_run.py'}
    backup = root / 'track_a_tools' / 'a5d_backup'
    for name in ('track_a_tools/run_a5d.sh', 'mtp_schedule.py', 'tests/test_mtp_dynamic.py', 'track_a_tools/check_a5d_run.py'):
        if (root / name).exists():
            errors.append(f'already exists: {name}')
    if backup.exists():
        errors.append(f'already exists: {backup}')
    for src in paths:
        path = HERE / 'payload' / src
        if not path.is_file():
            errors.append(f'missing bundle payload: {src}')
        elif src.endswith('.py'):
            compile(path.read_text(), str(path), 'exec')
    if errors:
        raise SystemExit('PRECHECK FAILED; no changes made.\n' + '\n'.join(errors))
    subprocess.run(['bash','-n',str(HERE / 'payload/run_a5d.sh')],check=True)
    print('PRECHECK OK: exact expected A5 sources')
    if args.check:
        return
    backup.mkdir(parents=False, exist_ok=False)
    for name in expected:
        (backup / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, backup / name)
    installed = []
    try:
        for src, dst in paths.items():
            target = root / dst
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
                temporary = Path(f.name)
                f.write((HERE / 'payload' / src).read_bytes())
            os.chmod(temporary, 0o755 if src.endswith('.sh') else 0o644)
            os.replace(temporary, target)
            installed.append(dst)
        manifest = {dst: digest(root / dst) for dst in paths.values()}
        (backup / 'installed.sha256.json').write_text(json.dumps(manifest, indent=2)+'\n')
    except BaseException:
        for dst in reversed(installed):
            target = root / dst
            if dst in expected:
                shutil.copy2(backup / dst, target)
            else:
                target.unlink(missing_ok=True)
        raise
    print('A5-D installed. Original sources saved at', backup)
    for dst, sha in manifest.items():
        print(f'{sha}  {dst}')

if __name__ == '__main__':
    main()
