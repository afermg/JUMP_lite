"""Explicit, hash-bound accounting overlay for two frozen-v1 DINO omissions.

Never edits a producer ledger or array. Only records exclusions, never features.
Default aggregation stays strict; consumers must explicitly provide this artifact.
"""
import hashlib
import json
from pathlib import Path
import sqlite3

PROTOCOL = 'frozen-v1-dual-exclusion-overlay-v1'
SOURCE = {
    'prep/model_inputs.py': '9621e57c4ff51ee6c94a14cc406181f1ba75bc69acc6cff99e365d8291b1dc4a',
    'reproducibility/table_s6/dual_dino.py': '2b8b07ee201d48f430e6dea84e355d29001b0bcba54ef1fa74f7ef907e64f537',
    'reproducibility/table_s6/reprocess.py': '76fe55c837c8ccfa2c80a5a86eb98213f2e1de7d40df07c3886e96df4c1c5225',
}
EXTRA = 'dinov2_dna_er_rna'
DUAL = 'dinov2_dual'
CONSTANT = 'Undefined z-score for constant channel'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def known_contract(contract):
    if (contract.get('source') != SOURCE or contract.get('dual') is not True
            or 'dinov2' not in contract.get('models', {})
            or contract.get('protocol') != 'JL-table-S6-candidate-20261112'):
        raise ValueError('Overlay requires exact attested frozen-v1 source and dual contract')


def additions(receipt, expected):
    models, excluded = set(receipt['models']), receipt['excluded']
    if models & set(excluded) or (models | set(excluded)) - expected:
        raise ValueError('Conflicting or unexpected model accounting')
    missing = expected - models - set(excluded)
    if not missing:
        return {}
    if (missing == {EXTRA, DUAL} and excluded.get('dinov2') == CONSTANT
            and 'dinov2' not in models):
        return {name: 'Not attempted after primary DINOv2 input rejection: ' + CONSTANT
                for name in sorted(missing)}
    if (missing == {EXTRA} and 'dinov2' in models and excluded.get(DUAL) == CONSTANT
            and DUAL not in models):
        return {EXTRA: 'Optional-pass preprocessing rejected (preserved dual receipt): ' + CONSTANT}
    raise ValueError('Unrecognized missing-product pattern; no automatic repair')


def build_overlay(roots, output):
    result = {'protocol': PROTOCOL, 'roots': {}, 'producer_modified': False,
              'policy': 'exclude whole model/well; not-attempted is not successful inference'}
    for item in roots:
        root = Path(item).resolve()
        if str(root) in result['roots']:
            raise ValueError('Duplicate overlay root')
        contract = json.loads((root / 'contract.json').read_text())
        known_contract(contract)
        status = json.loads((root / 'status.json').read_text())
        if status.get('stage') != 'complete' or status['processed'] != status['total']:
            raise ValueError('Extraction must be complete before overlay creation')
        bound = {name: sha(root / name) for name in ['contract.json', 'status.json']}
        expected = set(contract['models']) | {EXTRA, DUAL}
        entries = {}
        with sqlite3.connect(f'file:{root}/ledger.sqlite?mode=ro', uri=True) as db:
            db.execute('BEGIN')
            if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise ValueError('Ledger integrity failure')
            count = 0
            for site, checksum, text in db.execute('SELECT site, sha256, receipt FROM sites ORDER BY site'):
                count += 1
                added = additions(json.loads(text), expected)
                if added:
                    entries[site] = {'receipt_sha256': hashlib.sha256(text.encode()).hexdigest(),
                                     'output_sha256': checksum, 'add_excluded': added}
            if count != status['total']:
                raise ValueError('Ledger/status count mismatch')
        if any(sha(root / name) != h for name, h in bound.items()):
            raise ValueError('Producer state changed during overlay construction')
        result['roots'][str(root)] = {'bound_files': bound, 'entries': entries}
    with Path(output).open('x') as handle:
        json.dump(result, handle, indent=2)
    Path(output).chmod(0o444)
    return result


class ExclusionOverlay:
    def __init__(self, path, roots):
        self.path = Path(path)
        data = self.path.read_bytes()
        self.sha256 = hashlib.sha256(data).hexdigest()
        self.data = json.loads(data)
        if (self.data.get('protocol') != PROTOCOL
                or set(self.data['roots']) != {str(Path(r).resolve()) for r in roots}):
            raise ValueError('Overlay protocol or root set mismatch')
        self.remaining = set()
        for name, spec in self.data['roots'].items():
            root = Path(name)
            known_contract(json.loads((root / 'contract.json').read_text()))
            if set(spec['bound_files']) != {'contract.json', 'status.json'}:
                raise ValueError('Missing overlay source bindings')
            for file, checksum in spec['bound_files'].items():
                if sha(root / file) != checksum:
                    raise ValueError('Overlay source binding changed')
            self.remaining.update((name, site) for site in spec['entries'])

    def apply(self, root, site, checksum, text, expected):
        name = str(Path(root).resolve())
        receipt = json.loads(text)
        entry = self.data['roots'][name]['entries'].get(site)
        if entry is None:
            return receipt['excluded']
        if (entry['receipt_sha256'] != hashlib.sha256(text.encode()).hexdigest()
                or entry['output_sha256'] != checksum
                or entry['add_excluded'] != additions(receipt, expected)
                or not entry['add_excluded']):
            raise ValueError('Overlay entry differs from bound source or allowed derivation')
        self.remaining.remove((name, site))
        return {**receipt['excluded'], **entry['add_excluded']}

    def finish(self):
        if self.remaining or sha(self.path) != self.sha256:
            raise ValueError('Unused or changed overlay entries')
        for name, spec in self.data['roots'].items():
            if any(sha(Path(name) / file) != h for file, h in spec['bound_files'].items()):
                raise ValueError('Overlay-bound producer state changed')
