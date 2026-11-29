"""R1 appearance with the exact R0 visible geometry and local contrast histogram.

Only a training augmentation. Labels are never available to detector inference.
The matched scalar is max(abs(delta RGB)), as in the frozen visibility rule.
Full RGB residuals and spatial contrast correlations are deliberately not fixed.
"""
from __future__ import annotations
import heapq
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt


def fields_and_owners(shape, strokes):
    h, w = shape
    owner_canvas = Image.new("I", (w, h))
    owner_draw = ImageDraw.Draw(owner_canvas)
    for ident, stroke in enumerate(strokes, 1):
        for path in stroke.get("segments", [stroke.get("points")]):
            owner_draw.line(path, fill=ident, width=stroke["width"], joint="curve")
    owner = np.array(owner_canvas, dtype=np.int32)
    assert (owner > 0).any()
    # R0 fragments can have a one-pixel feather outside their painted line.
    # Assign that fringe to the nearest painted pixel; overlaps use last paint.
    missing = owner == 0
    _, nearest = distance_transform_edt(missing, return_indices=True)
    owner[missing] = owner[tuple(nearest[:, missing])]
    positive, negative = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    for width, bright in sorted({(s["width"], s["bright"]) for s in strokes}):
        canvas = Image.new("L", (w, h)); draw = ImageDraw.Draw(canvas)
        for stroke in strokes:
            if (stroke["width"], stroke["bright"]) != (width, bright):
                continue
            for path in stroke.get("segments", [stroke.get("points")]):
                draw.line(path, fill=255, width=1)
        center = np.asarray(canvas) > 0
        if not center.any():
            continue
        distance = distance_transform_edt(~center)
        sigma = width / 2.355
        field = np.where(distance <= 3 * sigma, np.exp(-.5 * (distance / sigma) ** 2), 0).astype(np.float32)
        target = positive if bright else negative
        np.maximum(target, field, out=target)
    return np.abs(positive - negative), owner


def assign_contrasts(original, capacity, priority):
    """Rank-match a multiset subject to exact uint8 headroom feasibility.

    Descending values choose the best eligible unassigned pixel. Every original
    pixel is feasible for its own value, so descending capacity matching cannot
    run out of eligible pixels. Original magnitude breaks equal-profile ties.
    """
    assert np.all(original <= capacity)
    values = np.sort(original)[::-1]
    positions = np.lexsort((np.arange(len(original)), -original.astype(int), -priority))
    if np.all(values <= capacity[positions]):
        result = np.empty_like(original); result[positions] = values
        return result, False
    by_capacity = np.argsort(-capacity, kind="stable")
    result = np.empty_like(original); available = []; cursor = 0
    for value in values:
        while cursor < len(original) and capacity[by_capacity[cursor]] >= value:
            index = int(by_capacity[cursor]); cursor += 1
            heapq.heappush(available, (-float(priority[index]), -int(original[index]), index))
        assert available
        index = heapq.heappop(available)[2]
        result[index] = value
    assert np.all(result <= capacity) and np.array_equal(np.sort(result), np.sort(original))
    return result, True


def matched_r1(clean, r0, truth, strokes):
    residual = r0.astype(np.int16) - clean.astype(np.int16)
    magnitude = np.abs(residual).max(2)
    dominant = np.take_along_axis(residual, np.abs(residual).argmax(2)[..., None], axis=2)[..., 0]
    sign = np.where(dominant >= 0, 1, -1).astype(np.int16)
    assert np.array_equal(truth, magnitude >= 3)
    field, owner = fields_and_owners(truth.shape, strokes)
    output = r0.copy(); assigned = magnitude.copy()
    constrained = buckets = 0
    for ident in np.unique(owner[truth]):
        for polarity in (-1, 1):
            selected = truth & (owner == ident) & (sign == polarity)
            if not selected.any():
                continue
            colors = clean[selected].astype(np.int16)
            capacity = (255 - colors.min(1)) if polarity > 0 else colors.max(1)
            values, fallback = assign_contrasts(magnitude[selected], capacity, field[selected])
            assigned[selected] = values
            output[selected] = np.clip(colors + polarity * values[:, None], 0, 255).astype(np.uint8)
            constrained += int(fallback); buckets += 1
            assert np.array_equal(np.sort(values), np.sort(magnitude[selected]))
    difference = np.abs(output.astype(np.int16) - clean.astype(np.int16)).max(2)
    actual_sign = np.sign((output.astype(np.int16) - clean.astype(np.int16)).sum(2))
    assert np.array_equal(output[~truth], r0[~truth])
    assert np.array_equal(difference, assigned)
    assert np.array_equal(difference >= 3, truth)
    assert np.array_equal(actual_sign[truth], sign[truth])
    histogram = {}
    for polarity in (-1, 1):
        selected = truth & (sign == polarity)
        before = np.bincount(magnitude[selected], minlength=256)
        after = np.bincount(difference[selected], minlength=256)
        assert np.array_equal(before, after)
        histogram[str(polarity)] = before.tolist()
    return output, dict(visible_pixels=int(truth.sum()), buckets=buckets,
        capacity_constrained_buckets=constrained,
        changed_rgb_pixels=int(np.any(output != r0, axis=2).sum()),
        redistributed_magnitude_pixels=int(np.count_nonzero(difference != magnitude)),
        polarity_magnitude_histogram=histogram,
        exact_visible_geometry=True, exact_local_histograms=True,
        unchanged_subthreshold_and_noninjected_pixels=True)


def numeric_checks():
    # Includes saturated backgrounds and a priority ordering that is infeasible
    # without the capacity-aware assignment. These tests protect label validity.
    cases = [([3, 6, 100], [3, 6, 100], [1., .8, .1]),
             ([3, 6, 100], [255, 255, 255], [1., .8, .1]),
             ([3, 3, 3], [3, 255, 4], [0., 0., 0.])]
    for values, caps, priority in cases:
        original = np.asarray(values, np.int16); capacity = np.asarray(caps, np.int16)
        actual, _ = assign_contrasts(original, capacity, np.asarray(priority))
        assert np.array_equal(np.sort(actual), np.sort(original)) and np.all(actual <= capacity)
    rng = np.random.default_rng(2026102507)
    for _ in range(100):
        capacity = rng.integers(3, 256, 200, dtype=np.int16)
        original = np.asarray([rng.integers(3, int(c) + 1) for c in capacity], np.int16)
        actual, _ = assign_contrasts(original, capacity, rng.random(200))
        assert np.array_equal(np.sort(actual), np.sort(original)) and np.all(actual <= capacity)
    return dict(capacity_cases=103, status="passed")
