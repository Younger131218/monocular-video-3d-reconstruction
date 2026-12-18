"""Edge-connected view selection for the LoopMap bridge. Slots are zero-based."""
import numpy as np
from scipy.sparse import csr_matrix


def shared_edges(faces):
    """Return adjacent face pairs, skipping boundaries and non-manifold edges."""
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    key = (edges[:, 0].astype(np.int64) << 32) | edges[:, 1]
    order = np.argsort(key)
    unique, first, counts = np.unique(key[order], return_index=True, return_counts=True)
    i = first[counts == 2]
    return order[i] // 3, order[i + 1] // 3


def proposals(faces, normals, labels, rounds=12):
    """Diffuse votes along the mesh. Never propagate via a corner or across a sharp fold."""
    a, b = shared_edges(faces)
    cosine = (normals[a] * normals[b]).sum(1)
    weight = np.clip((cosine - .5) * 2, 0., 1.).astype('f')
    graph = csr_matrix((weight, (a, b)), shape=(len(faces),) * 2)
    graph = graph + graph.T
    graph.setdiag(1.)
    graph.data /= np.repeat(np.asarray(graph.sum(1)).ravel(), np.diff(graph.indptr))
    seed = csr_matrix((np.ones(len(labels), 'f'), (np.arange(len(labels)), labels)))
    support = seed
    for _ in range(rounds):
        support = graph @ support
    support.data[support.data < .018] = 0
    support.eliminate_zeros()
    return support.tocsc(), (a, b)


def choose(support, original, quality):
    """quality(slot, ids) gives positive scores only for safe projections."""
    incumbent = np.zeros(len(original), 'f')
    winner = original.copy()
    best = np.zeros_like(incumbent)
    for slot in range(support.shape[1]):
        sl = slice(*support.indptr[slot:slot + 2])
        ids, votes = support.indices[sl], support.data[sl]
        if not len(ids):
            continue
        score = votes * quality(slot, ids)
        same = original[ids] == slot
        incumbent[ids[same]] = score[same]
        take = score > best[ids]
        winner[ids[take]] = slot
        best[ids[take]] = score[take]
    change = (best > 1.08 * incumbent) & (best > .075)
    return np.where(change, winner, original)


def restore_detail(refined, raw, strength):
    """Blend source detail back while retaining broad multi-view color corrections."""
    import cv2 as cv
    delta = raw.astype('f') - refined
    broad = cv.GaussianBlur(delta, (0, 0), 2.)
    correction = np.clip(delta - .85 * broad, -36, 36)
    luma = cv.cvtColor(raw, cv.COLOR_BGR2GRAY)
    contrast = cv.morphologyEx(luma, cv.MORPH_GRADIENT, np.ones((3, 3), 'uint8'))
    mask = np.clip((contrast.astype('f') - 36) / 80, 0, 1)
    return np.clip(np.rint(refined + (strength * mask[:, :, None]) * correction), 0, 255).astype('uint8')
