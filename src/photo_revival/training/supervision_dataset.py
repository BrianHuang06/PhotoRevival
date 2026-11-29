"""Role-aware CPU reader for supervision v2; does not modify any training recipe.

RGB arrays are float32 CHW in [-1,1]; masks are float32 1HW. Spatial
transformations must be applied jointly to every array (the reader supports
horizontal flip). Losses must use repair_mask/protect_mask explicitly.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


class SupervisionDataset:
    def __init__(self, release, *, verify_hashes=False):
        self.root = Path(release)
        protocol = _read(self.root/'protocol.json')
        if protocol['schema'] != 'sdxl_effective_supervision_v2':
            raise ValueError('Expected role-aware supervision v2')
        self.rows = {r['id']: r for r in _read(self.root/'train.json')}
        self.entries = _read(self.root/'training_conditions.json')
        self.verify_hashes = verify_hashes
        self.pools = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for i, e in enumerate(self.entries):
            r = self.rows[e['row_id']]
            if r['split'] != 'train' or r['source'] != e['source']:
                raise ValueError('Condition/source mismatch')
            self.pools[e['condition']+':'+e['role']][e['sampling_group']][e['source']].append(i)

    def __len__(self):
        return len(self.entries)

    def sample_index(self, rng, pool_probabilities):
        """Explicit pool mixture, then uniform group, uniform source, uniform case."""
        names = list(pool_probabilities)
        weights = np.array([pool_probabilities[k] for k in names],dtype=np.float64)
        if not names or any(k not in self.pools for k in names):
            raise ValueError('Select nonempty named pools from dataset.pools')
        if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError('Pool weights must be finite, nonnegative and have positive sum')
        pool = self.pools[names[int(rng.choice(len(names),p=weights/weights.sum()))]]
        group = pool[list(pool)[int(rng.integers(len(pool)))]]
        source = group[list(group)[int(rng.integers(len(group)))]]
        return source[int(rng.integers(len(source)))]

    def __getitem__(self, index):
        return self.load(index)

    def load(self, index, *, flip=False):
        e = self.entries[index]; r = self.rows[e['row_id']]
        full = e['condition'] == 'full_coverage'
        if e['condition'] not in ('automatic','full_coverage'):
            raise ValueError('Unknown conditioning mode')
        fields = dict(input='input',target='target',trusted_reference='trusted_reference',
                      uncertain='uncertain',effective_damage='effective_damage',
                      condition_mask='full_coverage_condition' if full else 'automatic',
                      repair_mask='full_coverage_repair' if full else 'repair',
                      protect_mask='full_coverage_protect' if full else 'protect')
        for name in ('condition_mask','repair_mask','protect_mask'):
            if Path(e[name]) != Path(r[fields[name]]):
                raise ValueError('Condition points to the wrong role mask')
        output = dict(id=e['id'],source=r['source'],sampling_group=r['sampling_group'],condition=e['condition'],role=e['role'])
        for key, field in fields.items():
            path = Path(r[field])
            if self.verify_hashes and hashlib.sha256(path.read_bytes()).hexdigest() != r['hashes'][field]:
                raise ValueError('Asset changed: '+str(path))
            with Image.open(path) as im:
                a = np.asarray(im.convert('RGB' if key in ('input','target') else 'L')).copy()
            if flip:
                a = a[:,::-1].copy()
            if key in ('input','target'):
                output[key] = np.transpose(a.astype(np.float32)/127.5-1,(2,0,1)).copy()
            else:
                if not np.isin(a,[0,255]).all():
                    raise ValueError('Nonbinary mask: '+str(path))
                output[key] = (a[None].astype(np.float32)/255).copy()
        t, u, c, repair, protect = (output[k]>0 for k in ('trusted_reference','uncertain','condition_mask','repair_mask','protect_mask'))
        if not np.array_equal(u,~t) or np.any((repair|protect)&(~t|~c)) or np.any(repair&protect):
            raise ValueError('Invalid role-mask contract')
        if not np.any(repair|protect):
            raise ValueError('Empty supervision entry')
        return output
