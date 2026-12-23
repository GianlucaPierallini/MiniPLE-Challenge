"""Derive explicitly labelled exploratory datasets from verified canonical prefixes."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parent.parent
NAMES = ('stage1_l2.bin', 'decay_l2.bin', 'decay_l3_qa.bin', 'decay_l3_style.bin', 'val_l2.bin', 'tokenizer.json')
# Exact reference hashes already verified against upstream/main:baselines/3b/data.sha256.
CANONICAL = dict(zip(NAMES, (
    '9f00d14ab300ca87c502f5f7ac5a74b2a17c2acab62f82e9f8513501cbdde454',
    '138786abc20a07f3e162b815ac71029fe65dbfd07cec06ea013499b0323fe007',
    '1c50faaeecd7f1b4dfbe3633c2482328336eab3125944c5cfde99382252f5b4c',
    '4781f76e372668310009b5f67578fb6393856212ac2853c3bf6554df4cd510de',
    'cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8',
    '78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272',
)))
PLANS = {'smoke': (2,1,2,1), 'pilot': (305,122,183,2), 'pilot50': (1525,610,915,10)}
T, B, A = 2048, 1, 8
TPS = T*B*A

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def copy_prefix(src, dst, size):
    with src.open('rb') as fi, dst.open('xb') as fo:
        while size:
            block = fi.read(min(size, 1024*1024))
            if not block:
                raise ValueError(f'Short source: {src}')
            fo.write(block)
            size -= len(block)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, default=ROOT.parent/'miniple-challenge/data/ultrafineweb_3b')
    p.add_argument('--kind', choices=PLANS, required=True)
    args = p.parse_args()
    src = args.source.resolve()
    dst = ROOT/'data'/{'smoke': 'track_a_smoke', 'pilot': 'track_a_10m', 'pilot50': 'track_a_50m'}[args.kind]
    if dst.exists() or dst.is_symlink():
        raise SystemExit(f'Refusing to overwrite {dst}')
    raw_meta = (src/'metadata.json').read_bytes()
    meta = json.loads(raw_meta)
    if meta.get('progressive_preparation') or meta.get('format_version') != 2 or meta.get('vocab_size') != 32768:
        raise ValueError('Expected finished canonical format-version-2 dataset')
    if meta.get('packing', {}).get('split_documents_across_output_files') is not False:
        raise ValueError('Unexpected packing metadata')
    if meta.get('seed') != 1337 or meta.get('mix_start_tokens') != 1_500_000_000:
        raise ValueError('Unexpected canonical seed or mix boundary')
    if meta.get('files', {}).get('val_l2.bin') != 5_000_001:
        raise ValueError('Unexpected validation count')
    for name in NAMES:
        print('Checking canonical:', name, flush=True)
        if name.endswith('.bin') and (src/name).stat().st_size != int(meta['files'][name])*2:
            raise ValueError(f'Invalid source length: {name}')
        if digest(src/name) != CANONICAL[name]:
            raise ValueError(f'Canonical SHA256 mismatch: {name}')
    pure, stable, decay, warmup = PLANS[args.kind]
    # stable_pattern=(L2,L2,L2,QA,L2,L2,L2,style), cooldown=(L2,L2,QA,style)
    assert stable*A % 8 == 0 and decay*A % 4 == 0
    n = {'stage1_l2.bin': pure*TPS,
         'decay_l2.bin': (stable*A*6//8 + decay*A*2//4)*B*T,
         'decay_l3_qa.bin': (stable*A//8 + decay*A//4)*B*T,
         'decay_l3_style.bin': (stable*A//8 + decay*A//4)*B*T}
    assert sum(n.values()) == (pure+stable+decay)*TPS
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.pilot-', dir=dst.parent) as temp:
        work = Path(temp)/'dataset'
        work.mkdir()
        for name, count in n.items():
            copy_prefix(src/name, work/name, 2*(count+1))
        for name in ('val_l2.bin', 'tokenizer.json'):
            shutil.copyfile(src/name, work/name)
        hashes = {name: digest(work/name) for name in NAMES}
        assert hashes['val_l2.bin'] == CANONICAL['val_l2.bin']
        assert hashes['tokenizer.json'] == CANONICAL['tokenizer.json']
        meta.update(stage1_tokens=(pure+stable)*TPS, decay_tokens=decay*TPS,
                    mix_start_tokens=pure*TPS, val_tokens=5_000_000,
                    files={**{name:count+1 for name,count in n.items()}, 'val_l2.bin':5_000_001})
        meta['packing']['note'] = ('Exploratory prefixes of document-disjoint canonical streams. '
                                  'Last document may be truncated; no tokens transferred between streams. '
                                  'One extra next-token label per training stream.')
        meta['exploratory_derivation'] = {
            'kind': args.kind, 'canonical_source_sha256': CANONICAL,
            'canonical_metadata_sha256': hashlib.sha256(raw_meta).hexdigest(),
            'source_prefix_offset_tokens': 0, 'consumed_tokens_by_file': n,
            'prefix_sha256': hashes, 'seed':1337, 'micro_batch':B, 'grad_accum':A,
            'seq_len':T, 'warmup_tokens':warmup*TPS, 'total_tokens':sum(n.values()),
            'pure_steps':pure, 'stable_mix_steps':stable, 'decay_steps':decay,
        }
        (work/'metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
        (work/'canonical_data.sha256').write_text(''.join(f'{CANONICAL[x]}  {x}\n' for x in NAMES))
        (work/'data.sha256').write_text(''.join(f'{hashes[x]}  {x}\n' for x in NAMES))
        if dst.exists():
            raise FileExistsError(dst)
        work.rename(dst)
    print(json.dumps(meta['exploratory_derivation'], indent=2))
    print('PASS:', dst)

if __name__ == '__main__':
    main()
