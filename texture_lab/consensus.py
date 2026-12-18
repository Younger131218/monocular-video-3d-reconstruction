"""Estimate a smooth, bounded atlas correction using observations of visible faces."""
from collections import defaultdict

import cv2 as cv
import numpy as np


def observations(scene, o, poses, good, images, old_uv, old, new_uv, new, atlases, read):
    """Reproject non-evaluation views. Scene must have the photo faces first."""
    reserved = good[np.rint(np.linspace(0, len(good) - 1, min(30, len(good)))).astype(int)]
    # Store only changed-face samples until the decision. The rest already have final UVs.
    pixels = defaultdict(list)
    pending = []
    costs = np.zeros((len(old), 4), 'f')
    atlas_ids = np.arange(max(atlases) + 1)
    buffers = np.stack([atlases.get(k, next(iter(atlases.values()))) for k in atlas_ids])

    def locate(uv, idx, bc):
        tri = uv[idx]
        xy = tri[:, 0] + (tri[:, 1] - tri[:, 0]) * bc[:, :1] + (tri[:, 2] - tri[:, 0]) * bc[:, 1:]
        x, y = (xy * 4096).astype('i').T
        return y * 4096 + x

    def append(atlas, xy, color):
        for a in np.unique(atlas):
            m = atlas == a
            pixels[a].append((xy[m], color[m]))

    for i in np.setdiff1d(good, reserved):
        cam = poses[i]
        image = read(images / cam['name'])
        h, w = image.shape[:2]
        image = cv.resize(image, (w // 2, h // 2), interpolation=cv.INTER_AREA)
        K = np.array(cam['K'])
        K[:2] *= .5
        K[:2, 2] += .25  # create_rays_pinhole samples pixel corners + 0.5
        rays = scene.create_rays_pinhole(o.core.Tensor(K), o.core.Tensor(np.array(cam['T'])),
                                         w // 2, h // 2)
        hit = scene.cast_rays(rays)
        faces = hit['primitive_ids'].numpy().ravel()
        keep = np.flatnonzero(faces < len(old))
        idx = faces[keep]
        bc = hit['primitive_uvs'].numpy().reshape(-1, 2)[keep]
        color = image.reshape(-1, 3)[keep]
        xy = locate(old_uv, idx, bc)
        moved = old[idx] != new[idx]
        append(old[idx[~moved]] // 28, xy[~moved], color[~moved])
        ids, rgb, before = idx[moved], color[moved], xy[moved]
        after = locate(new_uv, ids, bc[moved])
        pending.append((ids, rgb, before, after))
        for col, (label, pos) in enumerate(((old, before), (new, after))):
            texture = buffers.reshape(len(buffers), -1, 3)[label[ids] // 28, pos]
            error = np.abs(texture.astype('f') - rgb).mean(1)
            np.add.at(costs[:, col], ids, error)
        np.add.at(costs[:, 2], ids, 1)
        costs[np.unique(ids), 3] += 1
    accept = (costs[:, 3] >= 5) & (costs[:, 1] <= costs[:, 0] + costs[:, 2] * 1.25)
    for ids, rgb, before, after in pending:
        use = accept[ids]
        append(np.where(use, new[ids], old[ids]) // 28, np.where(use, after, before), rgb)
    return pixels, accept


def correct(canvas, samples):
    if not samples:
        return
    indices, colors = zip(*samples)
    idx, inverse = np.unique(np.concatenate(indices), return_inverse=True)
    inverse = inverse.ravel()
    base = canvas.reshape(-1, 3)[idx].astype('f')
    delta = np.concatenate(colors).astype('f') - base[inverse]
    # Downweight moving objects, highlights and misregistered high-contrast edges.
    weights = 1 / (1 + (np.abs(delta).mean(1) / 44) ** 2)
    sums = np.zeros((4096 * 4096, 4), 'f')
    sums[idx, 3] = np.bincount(inverse, weights)
    for k in range(3):
        sums[idx, k] = np.bincount(inverse, weights * delta[:, k])
    sums = sums.reshape(4096, 4096, 4)
    cv.GaussianBlur(sums, (7, 7), .95, dst=sums)
    for start in range(0, 4096, 128):
        block = sums[start:start + 128]
        dst = canvas[start:start + 128]
        density = block[:, :, 3:]
        trust = np.clip((density - .9) / 1.5, 0., 1.)
        update = trust * block[:, :, :3] / (.2 + density)
        dst[:] = np.clip(np.rint(dst + np.clip(update, -28, 28)), 0, 255)
