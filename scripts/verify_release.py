#!/usr/bin/env python3
"""Verify shipped file integrity, manifest dimensions and public column dictionary.

This checks distributed bytes, not the numerical validity of the model.
Run validate_data.py for numerical checks. Untracked local files are ignored.
"""
from pathlib import Path, PurePosixPath
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def verify(root=ROOT):
    root = Path(root).resolve()
    hashes = {}
    for line in (root/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        h, name = line.split(maxsplit=1)
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or name in hashes:
            raise ValueError(f'Unsafe or duplicate checksum path: {name}')
        hashes[name] = h
        p = root/name
        if not p.is_file() or sha(p) != h:
            raise ValueError(f'Missing file or SHA256 mismatch: {name}')
    manifest = json.loads((root/'RELEASE_MANIFEST.json').read_text(encoding='utf-8'))
    expected = set()
    dictionary = pd.read_csv(root/'docs/DATA_DICTIONARY.csv')
    if dictionary.duplicated(['file','column']).any():
        raise ValueError('Duplicate dictionary entry')
    for entry in manifest['files']:
        name = entry['file']; p = root/name
        if name in expected or hashes.get(name) != entry['sha256']:
            raise ValueError(f'Duplicate or inconsistent manifest entry: {name}')
        d = pd.read_csv(p)
        if d.shape != (entry['n_rows'],entry['n_columns']):
            raise ValueError(f'Manifest dimensions differ: {name}')
        if set(dictionary.loc[dictionary.file.eq(name),'column']) != set(d.columns):
            raise ValueError(f'Column dictionary differs: {name}')
        expected.add(name)
    if expected != set(dictionary.file):
        raise ValueError('Manifest and column dictionary cover different tables')
    if expected != {p.relative_to(root).as_posix() for p in (root/'data').rglob('*.csv') if p.relative_to(root).as_posix() in hashes}:
        raise ValueError('Manifest and checksummed data tables differ')
    print(f'[INTEGRITY] {len(hashes)} shipped file hashes and {len(expected)} data table schemas verified')
    return hashes

if __name__ == '__main__':
    verify()
