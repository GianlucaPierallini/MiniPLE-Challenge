#!/usr/bin/env python3
"""Build a clean source transfer archive; do not copy credentials, datasets or old runs."""
import argparse, hashlib, shutil, subprocess, tempfile, tarfile
from pathlib import Path
BASE='ab78ea34b49edc000e8dc05128857ce6b036c721'
HERE=Path(__file__).resolve().parent
CORE={
 'train.py':'d001e83a32feccacb410cdfde8641a770931b4f374345ab5bb86d80dc91bb5c3',
 'model.py':'0b3798553dde69f4c01d96ce711e3bb6908445eeddde6c2ef0e3998d01f7771b',
 'mtp_schedule.py':'59b30b668c6050721d81d5223bd8def9f25d9bf9f37ad8d8c6d807de6866fcb1',
 'muon.py':'1e97ad21b7f2473c1d753e683c027f2f452baf9820fb54d7681c643bf16e57d8',
 'sampled_softmax.py':'9035028cd44ac39a2a94bcbec9f278f4c354b4725d4271033d250c3c086cb11e',
 'attention_sinks.py':'53fbc80c7a58d4a5777211abd736ed64be8ab0826abe17e93db44fa440c9d95d',
 'track_a_tools/check_a5d_run.py':'3ef1e57453cb3df6e7ca56380cbfb62923e6103de6e009be4d91eff8ff72da7b',
 'track_a_tools/check_a4_run.py':'a5dc1d8070e3213ed91587a0073ebb0ee3c989664bcb6687ee3e48ee7017172d',
 'track_a_tools/run_a4.sh':'faed4db18baef2a677a1a6b2c82646f5dcc0bce98cca123edf629c1a9d80b119',
 'tests/test_mtp.py':'bcbdbda27ff668d944aebb02ed9cb704eb1bbefd26784642513ffd71ae0c9fef',
 'tests/test_mtp_dynamic.py':'5a38efc32deb1afd6488337db833ef3cdf98fbc4481e426f543e36c2de59d86d',
 'tests/test_local_window.py':'a39dc1d8ac65b763ffcdcd5f7895bb994f64ca27d6c015ccda55034e80cfbaa9',
}
CANONICAL={
 'stage1_l2.bin':'9f00d14ab300ca87c502f5f7ac5a74b2a17c2acab62f82e9f8513501cbdde454',
 'decay_l2.bin':'138786abc20a07f3e162b815ac71029fe65dbfd07cec06ea013499b0323fe007',
 'decay_l3_qa.bin':'1c50faaeecd7f1b4dfbe3633c2482328336eab3125944c5cfde99382252f5b4c',
 'decay_l3_style.bin':'4781f76e372668310009b5f67578fb6393856212ac2853c3bf6554df4cd510de',
 'tokenizer.json':'78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272',
 'val_l2.bin':'cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8',
}
PILOT_MANIFESTS={
 'data.sha256':'2b74a189132f1f31a10f83172aa942db70b605edc4506c3b1a3bcc881d88ab72',
 'metadata.json':'d19146a62946e51e08253d4beebf54535a2808b8e56521908c5b9040b50d71b5',
 'canonical_data.sha256':'c974c81dd43844e7692ace8b1874e5553e23d9bc32e6be3eba9d613ffa897378',
}
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def verify(base, entries):
    for name,want in entries.items():
        p=base/name
        if not p.is_file() or p.is_symlink() or digest(p)!=want: raise SystemExit(f'STOP: missing/symlink/hash mismatch: {p}')
        print('OK',name,flush=True)
def write_manifest(path,entries):
    path.write_text(''.join(f'{h}  {n}\n' for n,h in sorted(entries.items())),encoding='utf-8')
def run_git(root,*args): return subprocess.check_output(['git','-C',str(root),*args])
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--canonical',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); root=a.root.resolve(); can=a.canonical.resolve(); out=a.out.resolve(); pilot=root/'data/track_a_50m'
    if out.exists() or out.is_relative_to(root): raise SystemExit('Choose a new archive outside the worktree')
    if run_git(root,'rev-parse','HEAD').decode().strip()!=BASE: raise SystemExit('Wrong source commit')
    changed=set(run_git(root,'diff','--name-only','HEAD','-z').decode().rstrip('\0').split('\0'))
    if changed!={'train.py','model.py'}: raise SystemExit(f'Unexpected tracked changes: {changed}')
    verify(root,CORE); verify(can,CANONICAL); verify(pilot,PILOT_MANIFESTS)
    subprocess.run(['sha256sum','-c','data.sha256'],cwd=pilot,check=True)
    # The bundle contains only public-base Git history reachable from HEAD, not working files or config.
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='miniple-transfer-',dir=out.parent) as tmp:
        d=Path(tmp)/'miniple_remote_transfer'; d.mkdir(); ov=d/'overlay'; ov.mkdir()
        subprocess.run(['git','-C',str(root),'bundle','create',str(d/'base.bundle'),'HEAD'],check=True)
        (d/'source.patch').write_bytes(run_git(root,'diff','HEAD','--binary'))
        for name in CORE:
            if name in ('muon.py','sampled_softmax.py','attention_sinks.py'): continue
            dst=ov/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/name,dst)
        tools=ov/'track_a_tools'
        for name in ('run_geometry50.sh','run_final_3b.sh'):
            shutil.copy2(HERE/name,tools/name)
        shutil.copy2(HERE/'restore_remote.sh',d/'restore_remote.sh')
        write_manifest(tools/'canonical_transfer.sha256',{**CANONICAL,'metadata.json':digest(can/'metadata.json')})
        # Include hashes of frozen source, installed overlay, and critical original evaluator/installer files.
        source=dict(CORE)
        for path in ov.rglob('*'):
            if path.is_file(): source[str(path.relative_to(ov))]=digest(path)
        for name in ('scripts/install.sh','scripts/evaluate.py','scripts/evaluate_loss.py','requirements.txt','requirements-eval.txt'):
            source[name]=digest(root/name)
        write_manifest(tools/'remote_source.sha256',source)
        (d/'environment_local.txt').write_bytes(subprocess.check_output([__import__('sys').executable,'-m','pip','list','--format=freeze']))
        (d/'base_commit.txt').write_text(BASE+'\n')
        write_manifest(d/'transfer.sha256',{str(f.relative_to(d)):digest(f) for f in d.rglob('*') if f.is_file()})
        temp_archive=Path(tmp)/'transfer.tar.gz'
        with tarfile.open(temp_archive,'w:gz') as tar: tar.add(d,arcname=d.name)
        # Exclusive final path prevents accidental overwrite.
        with out.open('xb') as f, temp_archive.open('rb') as src: shutil.copyfileobj(src,f)
    print('TRANSFER READY',out,flush=True)
    print('Archive SHA256:',digest(out))
    print('DATA NOT INCLUDED: transfer canonical and pilot50 directories separately.')
if __name__=='__main__':main()
