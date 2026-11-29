"""Exact expected pre-quantization visible MSE under pixel-weight permutation."""
from ablate_selector_location_20261121 import OUT, HIST, PREVIOUS, items, np, im, process, write


def compare(group):
    rows = []
    for case in items(group):
        visible = im(case['visible'], 'L') > 0
        if not visible.any():
            continue
        mask = im(case['mask'], 'L') > 0
        y = im(case['input'])
        gt = im(case['target'])
        raw = im(case['base'])
        corrected, inverse, _, _ = process(y, mask, raw)
        with np.load(PREVIOUS / HIST[group] / (case['id'] + '.npz')) as cache:
            weights = cache['plain'].astype(float) / 255
        overlap = visible & mask
        w = weights[visible[mask], None]
        mu = weights.mean() if len(weights) else 0
        variance = weights.var() if len(weights) else 0
        d = inverse[overlap].astype(float) - gt[overlap]
        outside = y[visible & ~mask].astype(float) - gt[visible & ~mask]
        fixed = np.square(outside).sum()
        total = 3 * int(visible.sum())
        metrics = {}
        for branch, expert in [('raw', raw), ('corrected', corrected)]:
            h = expert[overlap].astype(float) - inverse[overlap]
            image = (fixed + np.square(d + mu*h).sum()) / total
            local = (fixed + np.square(d + w*h).sum()) / total
            random = image + variance * np.square(h).sum() / total
            if variance < 1e-16:
                assert abs(local-random) < 1e-7
            # MSE(w)=a*w*w+b*w+c for any scalar SDXL weight.
            metrics[branch] = dict(local=local, image=image, permuted=random,
                                   a=np.square(h).sum()/total, b=2*(d*h).sum()/total,
                                   c=(fixed+np.square(d).sum())/total)
        rows.append(dict(id=case['id'], source=case['source'], metrics=metrics))
    write(OUT / ('permutation_' + group + '.json'), rows)


if __name__ == '__main__':
    for dataset in ('material_fusion', 'thin_fusion'):
        compare(dataset)
