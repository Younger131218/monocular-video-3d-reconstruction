"""View selection helpers for the opt-in pinhole Bridge path."""

import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix


def project(points, T, K, resize):
    """Project pinhole vertices to the full source and the resized atlas tile."""
    pc = points @ T[:3, :3].T + T[:3, 3]
    z = pc[:, 2]
    q = pc[:, :2] / np.maximum(z[:, None], 1e-5)
    ideal = q * K.diagonal()[:2] + K[:2, 2]
    return ideal, (ideal + 0.5) * resize - 0.5, z


def visible_samples(depth, xy, z):
    """Check the projected centroid and three inner points using perspective-correct z.

    The depth map has half the source resolution. Unknown pixels are inconclusive.
    """
    h, w = depth.shape

    def observed(uv):
        x, y = ((uv + 0.5) * 0.5).astype(np.int32).T
        return depth[y.clip(0, h - 1), x.clip(0, w - 1)].astype("f")

    center = xy.mean(1)
    inv = 1.0 / z
    inv_center = inv.mean(1)
    d = observed(center)
    expected = 1.0 / inv_center
    blocked = (d > 0) & (d < 0.925 * expected)
    background = d > 1.12 * expected
    for corner in range(3):
        obs = observed((center + xy[:, corner]) * 0.5)
        est = 2.0 / (inv_center + inv[:, corner])
        blocked |= (obs > 0) & (obs < 0.925 * est)
        background &= obs > 1.12 * est
    return d, expected, blocked | background


def surface_neighbors(faces, normals):
    """Propagate labels only across manifold edges with a shallow bend."""
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(1, root)
    from texture_lab.coherence import shared_edges

    a, b = shared_edges(faces)
    weight = np.clip(2 * (normals[a] * normals[b]).sum(1) - 1, 0, 1).astype("f")
    graph = csr_matrix((weight, (a, b)), shape=(len(faces),) * 2)
    graph = graph + graph.T
    graph.eliminate_zeros()
    return graph


def photo_labels(scores, graph, block_size=8):
    """Smooth independent camera columns in blocks, preserving first-view tie order."""
    peak = scores.max(0)
    best = np.full(len(peak), -1, np.int32)
    winner = np.zeros_like(peak)
    den = np.maximum(1, np.asarray(graph.sum(1)).ravel())[:, None]
    for start in range(0, len(scores), block_size):
        prior = np.ascontiguousarray(
            (scores[start : start + block_size] / (peak + 1e-8)).T
        )
        smooth = prior
        for _ in range(8):
            step = graph @ smooth
            step *= 0.96
            step /= den
            step += 0.04
            step *= prior
            smooth = step
        ids = smooth.argmax(1)
        value = smooth[np.arange(len(peak)), ids]
        take = value > winner
        winner[take] = value[take]
        best[take] = start + ids[take]
    best[peak < 0.006] = -1
    return best


def winner_uv(vertices, faces, labels, cameras):
    """Reproject only the selected triangles, avoiding a views × vertices UV array."""
    coords = np.full((len(faces), 3, 2), -1, "f")
    for k, (T, K, resize, offset) in enumerate(cameras):
        ids = np.flatnonzero(labels == k)
        if len(ids):
            points = vertices[faces[ids]].reshape(-1, 3)
            _, img, _ = project(points, T, K, resize)
            coords[ids] = (img + offset).reshape(-1, 3, 2)
    return coords
