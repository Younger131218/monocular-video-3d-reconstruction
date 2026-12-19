"""Render a deterministic end-to-end example of two wall repairs, a real opening and three islands."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from check_geometry import Layer
from compare import Model
from enhance import run
from repair import PatchWriter
from retouch import o3


def make_wall(job):
    cache = job / 'sweep/dense/00_0'
    cache.mkdir(parents=True)
    (job / 'images').mkdir()
    model = job / 'baked/00_0/Model'
    model.mkdir(parents=True)
    x, y = np.meshgrid(np.arange(25)/4-3, np.arange(13)/4-1.5)
    vertices = np.column_stack([x.ravel(), np.zeros(x.size), -y.ravel()])
    faces = []
    for j in range(12):
        for i in range(24):
            # From left to right: open notch, missing rectangle, actual window.
            if (2 <= i < 5 and j < 9) or (10 <= i < 13 and 3 <= j < 10) or (18 <= i < 21 and 3 <= j < 10):
                continue
            a = i+25*j
            faces.extend([[a, a+1, a+26], [a, a+26, a+25]])
    for x, y, z in [(3.42, .8, .8), (3.57, .7, -.3), (3.4, .4, -1.)]:
        a = len(vertices)
        vertices = np.vstack([vertices, [[x, y, z], [x+.19, y, z+.06], [x+.12, y, z-.12]]])
        faces.append([a, a+1, a+2])
    faces = np.array(faces)
    normals = np.tile([0., 1., 0.], (len(vertices), 1))
    poses, depth = [], []
    h, w = 720, 1440
    K = np.array([[800, 0, w/2-.5], [0, 800, h/2-.5], [0, 0, 1.]])
    y, x = np.indices((h, w))
    down = (y+.5-h/2)/160
    slats = np.interp((y % 22)/22., [0, .28, .31, .38, .54, .90, 1], [26, 33, 152, 141, 75, 49, 30])
    for i, dx in enumerate(np.linspace(-.25, .25, 36)):
        T = np.array([[-1, 0, 0, dx], [0, 0, -1, 0], [0, -1, 0, 5], [0, 0, 0, 1.]])
        name = f'{i:06d}.png'
        poses.append(dict(K=K.tolist(), T=T.tolist(), name=name, D=[0.]*5))
        lateral = dx-(x+.5-w/2)/160
        post = (lateral+.95) % 1.5
        shade = np.where(post < .118, 70+55*post/.118, slats)+6*np.cos(lateral*7)
        image = np.stack([shade+16, shade+6, shade-7], axis=2).astype('uint8')
        window = (lateral >= 1.5) & (lateral < 2.25) & (down >= -.75) & (down < 1)
        wall = (abs(lateral) <= 3) & (abs(down) <= 1.5) & ~window
        image[~wall] = [164, 172, 183]
        depth.append(np.where(wall[1::2, 1::2], 5, 9).astype('float16'))
        cv.imencode('.png', image)[1].tofile(str(job / 'images' / name))
        if i == 17:
            texture = image
            camera = vertices @ T[:3, :3].T + T[:3, 3]
            uv = ((camera @ K.T)[:, :2]/camera[:, 2:] + .5)/[w, h]
    (cache / 'poses.json').write_text(json.dumps(poses), encoding='utf-8')
    np.save(cache / 'depth.npy', np.stack(depth))
    np.savez(cache / 'mesh.npz', v=vertices, n=normals, f=faces, c=np.zeros_like(vertices),
             good=np.arange(len(poses)), B=np.eye(3), cell=.05)
    (model / 'roof.obj').write_text('# Wavefront\nmtllib roof.mtl\n', encoding='ascii')
    writer = PatchWriter(model, 0, [], 'scene')
    try:
        writer.texture('wall', texture)
        ids, local = np.unique(faces, return_inverse=True)
        writer.add('scene', 'wall', vertices[ids]-np.median(vertices, axis=0),
                   local.reshape(-1, 3), normals[ids], uv[ids])
    finally:
        writer.close()
    return model


def render(folder):
    o = o3()
    model = Model(folder)
    part = Layer(o, model, np.ones(len(model.faces), bool))
    y, x = np.indices((612, 1440))
    rays = np.stack([(x+.5-650)/820, -np.ones_like(x), -(y+.5-306)/820], axis=2)
    origin = np.broadcast_to([0., 5., 0.], rays.shape)
    hit = np.isfinite(part.cast(o.core.Tensor(np.concatenate([origin, rays], axis=2).astype('f'))))
    frame = np.full((*hit.shape, 3), [80, 74, 70], 'uint8')
    frame[hit] = part.color(hit)
    return frame


def demo(root):
    root.mkdir(parents=True, exist_ok=False)
    job = root / 'source'
    model = make_wall(job)
    result = run(job, root / 'enhanced', top_gaps=True, preview=[0])
    if (result['choice'] != 'geometry' or result['cleanup']['removed_components'] != 3
            or result['patches']['wall_holes'] != 2 or result['patches']['top_gaps'] != 1
            or result['audit']['conflict_pixels'] or result['audit']['replaced_pixels']):
        raise RuntimeError('Unexpected synthetic reconstruction. Inspect enhanced/decision.json')
    repaired = root / 'enhanced/geometry/Model'
    output = np.vstack([render(model), np.full((8, 1440, 3), 230, 'uint8'), render(repaired)])
    cv.imencode('.png', output)[1].tofile(str(root / 'compare.png'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    demo(parser.parse_args().output.resolve())
