"""Prepare and analyze matched GM12878 chr10 ablations. Never submits jobs."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ('full_model', 'ic_ablation', 'hp_ablation')

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def prepare(kb, source):
    dest = ROOT / f'{kb}kb'
    inputs = dest / 'inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    prod = source / f'cells/GM12878.insitu/{kb}/10'
    exp = source / f'input/cells/GM12878.insitu/{kb}/10'
    mapping = {'sequence.txt': exp/'sequence.txt', 'experimental.dense': exp/'file_filled.dense',
               'unfilled.dense': exp/'file.dense', 'types.csv': prod/'input/lambda_types',
               'ic.txt': prod/('lambdas/lambda_0' if kb == 50 else 'input/lambda_ic_out_2_new'),
               'production_source.py': prod/'run_opt_sim_IC.py',
               'production_submission.slurm': prod/'run_opt_sim.slurm'}
    provenance = {}
    for name, path in mapping.items():
        sha = digest(path)
        target = inputs/name
        if target.exists() and digest(target) != sha:
            raise ValueError(f'Input changed: {target}; use a new output directory')
        if not target.exists(): shutil.copyfile(path, target)
        provenance[name] = {'source': str(path), 'sha256': sha}
    seq = np.loadtxt(inputs/'sequence.txt', dtype=str, ndmin=2)
    n = len(seq)
    ic_values = np.loadtxt(inputs/'ic.txt')
    if len(ic_values) != n-3 or not np.isfinite(ic_values).all():
        raise ValueError('IC length/values do not match sequence')
    for field in ['experimental', 'unfilled']:
        matrix = np.loadtxt(inputs/('experimental.dense' if field == 'experimental' else 'unfilled.dense'))
        if matrix.shape != (n, n): raise ValueError('Map/sequence shape mismatch')
        if field == 'experimental':
            if not np.isfinite(matrix).all() or (matrix < 0).any(): raise ValueError('Invalid filled map')
            np.save(inputs/'experimental.npy', matrix)
        else:
            observed = np.isfinite(matrix) & np.isfinite(matrix.T)
            matrix[~observed] = 0
            np.fill_diagonal(matrix, 0)
            valid = (matrix.sum(axis=0) > 0) & (matrix.sum(axis=1) > 0)
            np.save(inputs/'observed_pairs.npy', observed)
            np.save(inputs/'valid_bins.npy', valid)
        del matrix
    protocol = {'dt': .01, 'collapse_steps': 500000, 'collapse_kr': .005,
                'collapse_radius': 8. if kb == 50 else 14.,
                'block_steps': 1000 if kb == 50 else 10000,
                'production_blocks': 10000 if kb == 50 else 4000,
                'save_every_blocks': 10, 'replicates': 32 if kb == 50 else 96, 'temperature': 1.,
                'collision_rate': .1, 'initialization': 'spring spiral',
                'production_wall': 'flat-bottom harmonic collapse restraint retained; no spherical LJ wall', 'mu': 3.22, 'rc': 1.78}
    audit = {'dataset': 'GM12878 chr10', 'bin_bp': kb*1000, 'n_beads': n,
             'inputs': provenance, 'production': protocol,
             'comparison': 'fresh full-model control, omit IC, omit both types and IC; no refitting'}
    audit_path = dest/'audit.json'
    if audit_path.exists() and json.loads(audit_path.read_text()) != audit:
        raise ValueError('Audit changed; preserve existing experiment')
    audit_path.write_text(json.dumps(audit, indent=2))
    for model in MODELS:
        run = dest/'runs'/model
        run.mkdir(parents=True, exist_ok=True)
        spec = {'mode': 'production', 'sequence': str(inputs/'sequence.txt'),
                'types': str(inputs/'types.csv') if model != 'hp_ablation' else None,
                'ic': str(inputs/'ic.txt') if model == 'full_model' else None,
                'output': str(run), 'seed_base': 800000+kb*1000, 'protocol': protocol}
        path = run/'spec.json'
        if path.exists() and json.loads(path.read_text()) != spec: raise ValueError('Spec changed')
        path.write_text(json.dumps(spec, indent=2))
    print(f"Prepared {kb} kb: {n} beads; {protocol['replicates']} replicates x 3 models", flush=True)

def report(kb):
    from benchmark import run
    dest = ROOT/f'{kb}kb'
    audit = json.loads((dest/'audit.json').read_text())
    protocol = audit['production']
    for name, record in audit['inputs'].items():
        if digest(dest/'inputs'/name) != record['sha256']:
            raise ValueError(f'Input snapshot changed: {name}')
    models = []
    for model in MODELS:
        paths = []
        expected = json.loads((dest/'runs'/model/'spec.json').read_text())
        for replica in range(1, protocol['replicates']+1):
            folder = dest/'runs'/model/f'replica_{replica:02d}'
            meta = json.loads((folder/'metadata.json').read_text())
            if (meta['smoke'] or meta['spec'] != expected or
                meta['frames'] != protocol['production_blocks']//10 or
                meta['steps'] != protocol['block_steps']*protocol['production_blocks'] or
                meta['collapse_steps'] != 500000): raise ValueError(f'Protocol mismatch: {folder}')
            for path, sha in meta['inputs_sha256'].items():
                if digest(path) != sha: raise ValueError(f'Input changed: {path}')
            paths.append(str(folder/'map.npy'))
        models.append({'name': model, 'replicate_maps': paths, 'provenance_verified': True,
                       'provenance': str(dest/'audit.json'), 'protocol': protocol})
    cfg = {'status': 'verified', 'experimental_map': str(dest/'inputs/experimental.npy'),
           'valid_bins': str(dest/'inputs/valid_bins.npy'), 'pair_mask': str(dest/'inputs/observed_pairs.npy'),
           'bin_bp': kb*1000, 'origin_bp': 0, 'slice_bp': [55400000,80400000],
           'min_separation_bins': 3, 'max_separation_bins': audit['n_beads']-1,
           'bootstrap_samples': 1000, 'models': models,
           'preprocessing': 'Fixed unfilled-map mask; global mean scaling; no smoothing'}
    manifest = dest/'manifest.json'
    manifest.write_text(json.dumps(cfg, indent=2))
    run(manifest, dest/'results')

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['prepare','report'])
    p.add_argument('kb', type=int, choices=[50,10])
    p.add_argument('--source', type=Path, default=Path('/path/to/project/michrom/resolution'))
    a = p.parse_args()
    if a.stage == 'prepare': prepare(a.kb, a.source)
    else: report(a.kb)
