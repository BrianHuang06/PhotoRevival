"""Frozen native-pixel renderers for the 2026-10-25 research comparison.

R0 is traced, then checked byte-for-byte against the historical implementation.
R1 changes the appearance of those paths; R2 is withheld from training.
"""
from __future__ import annotations
import hashlib
import numpy as np
import cv2
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt


def seed_for(key):
    return int.from_bytes(hashlib.sha256(f"2026102503:{key}".encode()).digest()[:8], "little")


def transformed(array, job):
    value = np.rot90(array, job["rotate"])
    return (np.fliplr(value) if job["flip"] else value).copy()


def labels(clean, damaged, support):
    difference = np.abs(damaged.astype(np.int16) - clean.astype(np.int16)).max(2)
    truth, invisible = support & (difference >= 3), support & (difference < 3)
    assert np.array_equal(damaged[~support], clean[~support])
    assert np.array_equal(truth, difference >= 3) and not (truth & invisible).any()
    return truth, invisible


def trace_r0(clean, job):
    """Return historical arrays plus actual stroke geometry, without RNG changes."""
    image = transformed(clean, job)
    h, w = image.shape[:2]
    strokes, skipped = [], []
    if job["control"]:
        return image, np.zeros((h, w), bool), np.zeros((h, w), bool), strokes, skipped
    rng = np.random.default_rng(job["seed"])
    if job["group"] == "legacy_lines":
        damaged = image.astype(np.float32).copy()
        support = np.zeros((h, w), bool)
        for index in range(int(rng.integers(3, 9))):
            bright = bool(index % 2)
            opacity = rng.uniform(.08, .35) if rng.random() < .35 else rng.uniform(.35, .95)
            center = rng.uniform(.15, .85, 2) * [w, h]
            angle = rng.uniform(0, np.pi)
            direction = np.array([np.cos(angle), np.sin(angle)])
            cross = np.array([-direction[1], direction[0]])
            length = rng.uniform(.15, .95) * min(h, w)
            bend = 0 if index % 3 == 0 else rng.uniform(-.1, .1) * min(h, w)
            points = [tuple(center + t * length * direction + bend * np.sin((t + .5) * np.pi) * cross)
                      for t in np.linspace(-.5, .5, 41)]
            width = int(rng.choice([1, 2, 3, 4, 6]))
            layer = Image.new("L", (w, h))
            ImageDraw.Draw(layer).line(points, fill=255, width=width, joint="curve")
            selected = np.asarray(layer) > 0
            support |= selected
            alpha = selected.astype(np.float32) * opacity
            color = int(rng.integers(220, 251) if bright else rng.integers(5, 36))
            damaged = damaged * (1 - alpha[:, :, None]) + color * alpha[:, :, None]
            kind = "weak" if opacity <= .35 else "thick" if width >= 3 else "thin"
            strokes.append(dict(points=points, width=width, bright=bright, opacity=float(opacity),
                                actual_class=kind + ("_bright" if bright else "_dark")))
        damaged = np.rint(damaged).clip(0, 255).astype(np.uint8)
    else:
        kind, polarity = job["group"].split("_")
        canvas = Image.new("L", (w, h)); draw = ImageDraw.Draw(canvas)
        if kind == "short":
            count, lengths, opacity = int(rng.integers(18, 43)), (7, 65), (.25, .95)
        elif kind == "broken":
            count, lengths, opacity = int(rng.integers(9, 20)), (45, 240), (.18, .90)
        elif kind == "faint":
            count, lengths, opacity = int(rng.integers(18, 39)), (8, 115), (.045, .23)
        else:
            raise ValueError(kind)
        common_angle = rng.uniform(0, np.pi)
        for _ in range(count):
            center = rng.uniform(.03, .97, 2) * [w, h]
            angle = common_angle + rng.normal(0, .17) if rng.random() < .35 else rng.uniform(0, np.pi)
            direction = np.array([np.cos(angle), np.sin(angle)])
            cross = np.array([-direction[1], direction[0]])
            length = rng.uniform(*lengths); n = max(3, int(length / 4))
            t = np.linspace(-.5, .5, n)
            drift = np.cumsum(rng.normal(0, .45, n)); drift -= drift.mean()
            points = center + t[:, None] * length * direction + drift[:, None] * cross
            width = int(rng.choice([1, 1, 1, 2, 2, 3] if kind == "broken" else [1, 1, 1, 2]))
            strength = rng.uniform(*opacity)
            kept = []
            for j in range(n - 1):
                segment = [tuple(points[j]), tuple(points[j + 1])]
                if kind == "broken" and rng.random() < .38:
                    skipped.append(segment); continue
                local = strength * rng.uniform(.55, 1.)
                draw.line(segment, fill=max(1, round(local * 255)), width=width)
                kept.append(segment)
            strokes.append(dict(segments=kept, width=width, bright=polarity == "bright",
                                opacity=float(strength), actual_class=job["group"]))
        alpha = np.asarray(canvas).astype(np.float32) / 255
        if rng.random() < .6:
            alpha = .65 * alpha + .35 * cv2.GaussianBlur(alpha, (3, 3), .55)
        alpha *= rng.uniform(.65, 1., (h, w)).astype(np.float32)
        target = float(rng.uniform(220, 256) if polarity == "bright" else rng.uniform(0, 36))
        damaged = np.rint(image.astype(np.float32) * (1 - alpha[..., None]) + target * alpha[..., None]).clip(0, 255).astype(np.uint8)
        support = alpha > 0
    truth, invisible = labels(image, damaged, support)
    return damaged, truth, invisible, strokes, skipped


def composition(job, strokes):
    if job["group"] != "legacy_lines":
        return job["group"]
    # Training long-line images contain mixed strokes, unlike evaluation classes.
    return "legacy_composition:" + "|".join(sorted({s["actual_class"] for s in strokes}))


def gaussian_r1(clean, r0, truth0, strokes, skipped):
    h, w = clean.shape[:2]
    positive, negative = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    support = np.zeros((h, w), bool)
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
        local_support = distance <= 3 * sigma
        field = np.where(local_support, np.exp(-.5 * (distance / sigma) ** 2), 0).astype(np.float32)
        np.maximum(positive if bright else negative, field, out=positive if bright else negative)
        support |= local_support
    difference0 = np.abs(r0.astype(np.int16) - clean.astype(np.int16)).max(2)
    peak = float(np.percentile(difference0[truth0], 95))
    damaged = np.rint(clean.astype(np.float32) + peak * (positive - negative)[..., None]).clip(0, 255).astype(np.uint8)
    truth, invisible = labels(clean, damaged, support)
    gaps = Image.new("L", (w, h)); draw = ImageDraw.Draw(gaps)
    for path in skipped:
        draw.line(path, fill=255, width=1)
    gaps = np.asarray(gaps) > 0
    return damaged, truth, invisible, dict(peak=peak, support_pixels=int(support.sum()),
        skipped_path_pixels=int(gaps.sum()), skipped_path_pixels_in_actual_support=int((gaps & support).sum()),
        visible_pixels=int(truth.sum()), invisible_pixels=int(invisible.sum()))


def withheld_r2(clean, source_id, width, delta, polarity):
    """Four separate tracks, two interrupted; bipolar, finite radial kernels.

    Nearest centerline pixel supplies the local transverse displacement. The
    shoulder center is offset 2sigma along each curve's fixed nominal normal;
    endpoint distance is retained. Rasterization is explicitly part of R2.
    """
    assert clean.shape == (512, 512, 3)
    rng = np.random.default_rng(seed_for("withheld:" + source_id))
    effect = np.zeros((512, 512), np.float32)
    instances = np.zeros((512, 512), np.uint8)
    yy, xx = np.indices((512, 512)); sigma = width / 2.355
    for ident, (cx, cy) in enumerate(((128, 128), (384, 128), (128, 384), (384, 384)), 1):
        angle = rng.uniform(0, np.pi)
        direction = np.array([np.cos(angle), np.sin(angle)])
        normal = np.array([-direction[1], direction[0]])
        t = np.linspace(-76, 76, 77); phase = rng.uniform(0, 2 * np.pi)
        drift = 4 * np.sin(np.linspace(0, 2 * np.pi, len(t)) + phase)
        points = np.rint(np.array([cx, cy]) + t[:, None] * direction + drift[:, None] * normal).astype(int)
        canvas = Image.new("L", (512, 512)); draw = ImageDraw.Draw(canvas)
        for j in range(len(points) - 1):
            if ident >= 3 and j % 12 >= 7:
                continue
            draw.line([tuple(points[j]), tuple(points[j + 1])], fill=255, width=1)
        dist, nearest = distance_transform_edt(~(np.asarray(canvas) > 0), return_indices=True)
        dx, dy = xx - nearest[1], yy - nearest[0]
        transverse = dx * normal[0] + dy * normal[1]
        along = dx * direction[0] + dy * direction[1]
        shoulder = np.sqrt((transverse - 2 * sigma) ** 2 + along ** 2)
        support = (dist <= 3 * sigma) | (shoulder <= 3 * 1.4 * sigma)
        field = np.where(dist <= 3 * sigma, np.exp(-.5 * (dist / sigma) ** 2), 0)
        field -= .35 * np.where(shoulder <= 3 * 1.4 * sigma, np.exp(-.5 * (shoulder / (1.4 * sigma)) ** 2), 0)
        field /= np.max(np.abs(field))
        assert not (support & (instances > 0)).any()
        effect += field.astype(np.float32); instances[support] = ident
    damaged = np.rint(clean.astype(np.float32) + (delta if polarity == "bright" else -delta) * effect[..., None]).clip(0, 255).astype(np.uint8)
    truth, invisible = labels(clean, damaged, instances > 0)
    assert all((truth & (instances == ident)).any() for ident in range(1, 5))
    return damaged, truth, invisible, instances
