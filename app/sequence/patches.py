"""Conservative triangulation of bounded, locally coplanar mesh holes."""

import cv2 as cv
import numpy as np
from scipy.spatial import Delaunay, QhullError


def loops(F, N):
    edge = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    a, b = edge.T
    token = np.minimum(a, b).astype(np.int64) * N + np.maximum(a, b)
    _, idx, cc = np.unique(token, return_index=True, return_counts=True)
    e = edge[idx[cc == 1]]
    left = np.bincount(e[:, 0], minlength=N)
    right = np.bincount(e[:, 1], minlength=N)
    adj = {a: b for a, b in e if left[a] == 1 and right[a] == 1}
    while adj:
        a, b = adj.popitem()
        path = [a]
        while b in adj:
            path.append(b)
            b = adj.pop(b)
        if b == a and len(path) >= 3:
            yield np.array(path)


def bridge(V, F, N, C, cell):
    add = []
    check = []
    for path in loops(F, len(V)):
        if len(path) > 150:
            continue
        P = V[path].astype("d")
        origin = P.mean(0)
        P = (P - origin) / cell
        if np.max(np.linalg.norm(P, axis=1)) > 19:
            continue
        area = np.cross(P, np.roll(P, -1, axis=0)).sum(0)
        normal = N[path].mean(0)
        if np.linalg.norm(normal) < 0.53 or np.dot(area, normal) > -0.45:
            continue
        normal /= np.linalg.norm(normal)
        _, ss, Q = np.linalg.svd(P, full_matrices=False)
        if (
            ss[1] < 0.24
            or ss[-1] > 0.74 * np.sqrt(len(P))
            or abs(Q[-1] @ normal) < 0.69
        ):
            continue
        if (
            np.percentile(
                np.linalg.norm(C[path] - np.median(C[path], axis=0), axis=1), 85
            )
            > 0.25
        ):
            continue
        flat = (P @ Q[:2].T).astype("f")
        if len(path) == 3:
            tri = np.arange(3).reshape(1, 3)
        else:
            try:
                tri = Delaunay(flat).simplices
            except QhullError:
                continue
            cent = flat[tri].mean(1)
            inside = [
                cv.pointPolygonTest(flat, (float(a), float(b)), False) > 0
                for a, b in cent
            ]
            tri = tri[inside]
            if len(tri) != len(path) - 2:
                continue
            edges = set(
                tuple(sorted((a, b))) for f in tri for a, b in zip(f, np.roll(f, -1))
            )
            if any(
                tuple(sorted((i, (i + 1) % len(path)))) not in edges
                for i in range(len(path))
            ):
                continue
        a, b, c = P[tri].transpose(1, 0, 2)
        norms = np.cross(b - a, c - a)
        if (np.linalg.norm(norms, axis=1) < 0.01).any():
            continue
        flip = (norms @ normal) < 0
        tri[flip] = tri[flip][:, ::-1]
        add.extend(path[tri])
        check.append((len(path), np.linalg.norm(area) / 2))
    return np.asarray(add, dtype="i").reshape(-1, 3), len(check)
