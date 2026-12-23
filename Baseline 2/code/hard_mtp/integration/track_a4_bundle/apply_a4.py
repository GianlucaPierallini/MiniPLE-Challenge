#!/usr/bin/env python3
"""Install the A4 experiment over the exact post-50M A5-D sources."""
import argparse, fcntl, hashlib, json, os, shutil, subprocess, tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
FILES={'train.py':'train.py','run_a4.sh':'track_a_tools/run_a4.sh','check_a4_run.py':'track_a_tools/check_a4_run.py','test_local_window.py':'tests/test_local_window.py'}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--check',action='store_true');a=p.parse_args()
    root=a.root.resolve();expected=json.loads((HERE/'expected_before.json').read_text());errors=[]
    for name,want in expected.items():
        path=root/name;actual=digest(path) if path.is_file() else 'MISSING'
        if actual!=want:errors.append(f'{name}: expected {want}, got {actual}')
    backup=root/'track_a_tools/a4_backup'
    for name in list(FILES.values())[1:]:
        if (root/name).exists():errors.append(f'already exists: {name}')
    if backup.exists():errors.append(f'already exists: {backup}')
    for name in FILES:
        src=HERE/'payload'/name
        if not src.is_file():errors.append(f'Missing payload {name}')
        elif name.endswith('.py'):compile(src.read_text(),str(src),'exec')
    if errors:raise SystemExit('PRECHECK FAILED; no sources changed.\n'+'\n'.join(errors))
    subprocess.run(['bash','-n',str(HERE/'payload/run_a4.sh')],check=True)
    print('PRECHECK OK: exact post-50M A5-D sources')
    if a.check:return
    lock=root/'runs/track_a/.a5_gpu.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Another A5/A4 job is active; no sources changed')
        for name,want in expected.items():
            if digest(root/name)!=want:raise SystemExit('Sources changed since precheck; abort')
        backup.mkdir(exist_ok=False);shutil.copy2(root/'train.py',backup/'train.py')
        (backup/'expected_before.json').write_text(json.dumps(expected,indent=2)+'\n')
        installed=[]
        try:
            for src,dst in FILES.items():
                target=root/dst
                if dst!='train.py' and target.exists():raise FileExistsError(target)
                with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as tmp:
                    tmp.write((HERE/'payload'/src).read_bytes());temp=Path(tmp.name)
                os.chmod(temp,0o755 if src.endswith('.sh') else 0o644);os.replace(temp,target);installed.append(dst)
            (backup/'installed.sha256.json').write_text(json.dumps({dst:digest(root/dst) for dst in FILES.values()},indent=2)+'\n')
        except BaseException:
            for dst in reversed(installed):
                if dst=='train.py':shutil.copy2(backup/'train.py',root/dst)
                else:(root/dst).unlink(missing_ok=True)
            raise
    print('A4 installed; original trainer saved at',backup)
if __name__=='__main__':main()
