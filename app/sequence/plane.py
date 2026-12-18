import ctypes as c
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import pycolmap as pc
from base import o3
from gpu_match import I, Matcher, P
from sfm import read

o = o3()
cv.setNumThreads(3)


def views_of(r, files):
    vv = []
    for v in sorted(r.images.values(), key=lambda v: v.name):
        cam = v.camera
        K = cam.calibration_matrix()
        K[:2, 2] -= 0.5
        dist = np.zeros(5)
        if cam.model_name == "SIMPLE_RADIAL":
            dist[0] = cam.params[-1]
        T = np.eye(4)
        T[:3] = v.cam_from_world().matrix()
        ids = {
            v.points2D[int(idx)].point3D_id for idx in v.get_observation_point2D_idxs()
        }
        if len(ids) >= 32:
            vv.append(
                dict(
                    name=v.name,
                    original=files[v.name],
                    K=K.tolist(),
                    D=dist.tolist(),
                    T=T.tolist(),
                    ids=ids,
                )
            )
    return vv, {i: p.xyz.copy() for i, p in r.points3D.items()}


F = c.c_float


class Sweep(Matcher):
    def __init__(self):
        self.cu = c.WinDLL("nvcuda.dll")
        self.call("cuInit", 0)
        self.ctx = P()
        self.call("cuDevicePrimaryCtxRetain", c.byref(self.ctx), 0)
        self.call("cuCtxSetCurrent", self.ctx)
        self.mod = P()
        self.alloc = []
        self.call(
            "cuModuleLoadData",
            c.byref(self.mod),
            Path(__file__).with_name("plane.ptx").read_bytes(),
        )
        for k in ["cost", "average", "choose", "agree", "bridge"]:
            f = P()
            self.call("cuModuleGetFunction", c.byref(f), self.mod, k.encode())
            setattr(self, k, f)

    def write(self, p, x):
        self.call("cuMemcpyHtoD_v2", p, P(x.ctypes.data), c.c_size_t(x.nbytes))

    def compute(self, images, neighbors, transforms, bounds, median, levels=160):
        data = np.ascontiguousarray(images, dtype="uint8")
        N, h, w = data.shape
        im = self.mem(data.nbytes)
        depth = self.mem(data.size * 4)
        result = self.mem(data.size * 4)
        self.write(im, data)
        self.call("cuMemsetD8_v2", depth, 0, c.c_size_t(data.size * 4))
        mat = self.mem(13 * 4 * 32)
        a = self.mem(h * w * levels)
        b = self.mem(h * w * levels)
        grid = ((w + 31) // 32, (h + 7) // 8)

        def batch(fun, *args):
            argv = (P * len(args))(*[c.addressof(a) for a in args])
            self.call(
                "cuLaunchKernel", fun, *grid, levels, 32, 8, 1, 0, None, argv, None
            )

        for i, js in enumerate(neighbors):
            if len(js) < 3:
                continue
            ms = np.stack(
                [np.r_[transforms[i][j].ravel(), j] for j in (js + js)[:4]]
            ).astype("f")
            self.write(mat, ms)
            low, high = bounds[i]
            lo = F(1 / high)
            step = F((1 / low - 1 / high) / (levels - 1))
            batch(self.cost, im, mat, I(w), I(h), I(i), lo, step, a)
            batch(self.average, a, b, I(w), I(h))
            self.launch(
                self.choose,
                grid,
                (32, 8),
                b,
                depth,
                I(w),
                I(h),
                I(levels),
                I(i),
                lo,
                step,
            )
        for i, js in enumerate(neighbors):
            if not js:
                self.launch(
                    self.agree,
                    grid,
                    (32, 8),
                    depth,
                    mat,
                    result,
                    I(w),
                    I(h),
                    I(i),
                    I(0),
                    F(0.01),
                    I(2),
                )
                continue
            ms = np.stack([np.r_[transforms[i][j].ravel(), j] for j in js]).astype("f")
            self.write(mat, ms)
            self.launch(
                self.agree,
                grid,
                (32, 8),
                depth,
                mat,
                result,
                I(w),
                I(h),
                I(i),
                I(len(js)),
                F(0.016 * median),
                I(2 if len(js) >= 8 else 1),
            )
        argv = (result, im, depth, I(w), I(h), I(N))
        args = (P * len(argv))(*[c.addressof(a) for a in argv])
        self.call(
            "cuLaunchKernel", self.bridge, *grid, N, 32, 8, 1, 0, None, args, None
        )
        return self.get(depth, data.size).view("f").reshape(data.shape)


def scan(vv, pts, folder, temp, res=176):
    N = len(vv)
    if N < 5:
        raise ValueError("Insufficient cameras")
    mtx = []
    cols = []
    gray = []
    bounds = []
    mid = []
    centers = []
    T = []
    fwd = []
    for v in vv:
        src = read(folder / v["name"])
        H, W = src.shape[:2]
        h = round(H * 0.5)
        w = round(W * 0.5)
        k = np.array(v["K"])
        K = k.copy()
        K[:2] *= 0.5
        K[:2, 2] -= 0.25
        mtx.append(K)
        maps = cv.initUndistortRectifyMap(
            k, np.array(v["D"]), np.eye(3), K, (w, h), cv.CV_16SC2
        )
        im = cv.remap(
            cv.GaussianBlur(src, (3, 3), 0.72),
            *maps,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        cols.append(cv.cvtColor(im, cv.COLOR_BGR2RGB))
        g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
        d = g - cv.blur(g, (11, 11))
        s = cv.blur(d * d, (9, 9))
        gray.append(
            np.clip(92 + g * 0.29 + 34 * d / np.sqrt(49 + s), 5, 250).astype("uint8")
        )
        a = np.array(v["T"])
        T.append(a)
        centers.append(-a[:3, :3].T @ a[:3, 3])
        fwd.append(a[2, :3])
        q = np.array([pts[p] for p in v["ids"]]) @ a[2, :3] + a[2, 3]
        m = np.median(q)
        mid.append(m)
        bounds.append(
            (
                max(m * 0.115, min(m * 0.52, np.percentile(q, 1) * 0.66)),
                min(m * 2.9, max(m * 1.65, np.percentile(q, 97) * 1.25)),
            )
        )
    median = np.median(mid)
    if not (median > 0 and np.isfinite(median)):
        raise ValueError("Unstable scene scale")
    centers = np.array(centers)
    fwd = np.array(fwd)
    neighbors = []
    transforms = []
    for i, v in enumerate(vv):
        cand = []
        tr = {}
        for j in range(max(0, i - 22), min(N, i + 23)):
            if j == i:
                continue
            shared = len(v["ids"] & vv[j]["ids"])
            if shared < 8:
                continue
            dif = centers[j] - centers[i]
            ratio = np.linalg.norm(dif) / max(1e-6, mid[i])
            angle = fwd[j] @ fwd[i]
            if ratio < 0.0045 or ratio > 0.64 or angle < 0.54:
                continue
            quality = shared**0.51 * np.exp(
                -0.93 * abs(np.log(ratio / 0.069))
                - 3 * (1 - angle)
                - 0.022 * abs(i - j)
            )
            cand.append((quality, j))
            q = mtx[j] @ (T[j] @ np.linalg.inv(T[i]))[:3]
            q[:, :3] = q[:, :3] @ np.linalg.inv(mtx[i])
            tr[j] = q
        order = []
        score = dict((j, float(q)) for q, j in cand)
        while score and len(order) < 14:
            j = max(score, key=score.get)
            order.append(j)
            del score[j]
            if len(order) < 4:
                for k in score:
                    if (k - i) * (j - i) > 0:
                        score[k] *= 0.57
        transforms.append(tr)
        neighbors.append(order)
    t = time.perf_counter()
    gpu = Sweep()
    try:
        z = gpu.compute(gray, neighbors, transforms, bounds, median)
    finally:
        gpu.close()
    t1 = time.perf_counter()
    cell = median / res
    vol = o.pipelines.integration.ScalableTSDFVolume(
        voxel_length=cell,
        sdf_trunc=cell * 4.5,
        color_type=o.pipelines.integration.TSDFVolumeColorType.RGB8,
        depth_sampling_stride=4,
    )
    good = []
    for i, a in enumerate(z):
        if not median * 0.085 < mid[i] < median * 6:
            continue
        dep = cv.medianBlur(a, 5)
        dep = cv.bilateralFilter(dep, 5, float(0.015 * median), 2.1)
        dep[(dep > median * 2.55) | (dep < median * 0.055)] = 0
        if np.count_nonzero(dep) < 0.024 * dep.size:
            continue
        good.append(i)
        if len(good) % max(1, N // 78) != 0:
            continue
        image = o.geometry.RGBDImage.create_from_color_and_depth(
            o.geometry.Image(cols[i]),
            o.geometry.Image(dep),
            depth_scale=1.0,
            depth_trunc=3 * median,
            convert_rgb_to_intensity=False,
        )
        K = mtx[i]
        cam = o.camera.PinholeCameraIntrinsic(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        vol.integrate(image, cam, T[i])
    if len(good) < 3:
        raise ValueError("Too few consistent views")
    mesh = vol.extract_triangle_mesh()
    if len(mesh.triangles) < 100:
        raise ValueError("No connected surfaces")
    labels, counts, _ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(
        np.asarray(counts)[np.asarray(labels)] < max(18, min(max(counts) * 0.0007, 78))
    )
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) > 210000:
        mesh = mesh.simplify_vertex_clustering(
            voxel_size=cell * max(1.18, (len(mesh.triangles) / 196000) ** 0.5)
        )
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh = mesh.filter_smooth_taubin(3)
    mesh.compute_vertex_normals()
    v, n, c, f = [
        np.asarray(item)
        for item in (
            mesh.vertices,
            mesh.vertex_normals,
            mesh.vertex_colors,
            mesh.triangles,
        )
    ]
    clean = (
        np.isfinite(v).all(1)
        & np.isfinite(n).all(1)
        & (np.linalg.norm(n, axis=1) > 0.99)
        & np.isfinite(c).all(1)
    )
    f = f[clean[f].all(1)]
    if len(f) < 100:
        raise ValueError("No reliable mesh")
    arr = np.array([vv[i]["T"] for i in good])
    Z = -np.median(arr[:, 1, :3], axis=0)
    Z /= np.linalg.norm(Z)
    X = arr[len(arr) // 2, 0, :3]
    X -= Z * (Z @ X)
    X /= np.linalg.norm(X)
    B = np.stack([X, np.cross(Z, X), Z])
    np.savez(
        temp / "mesh.npz",
        v=v.astype("f"),
        n=n.astype("f"),
        c=c.astype("f"),
        f=f.astype("i"),
        B=B,
        good=good,
        cell=cell,
    )
    np.save(temp / "depth.npy", z.astype("float16"))
    return dict(
        integrated=len(good) // max(1, N // 78),
        depth=len(good),
        faces=len(f),
        sweep=t1 - t,
        merge=time.perf_counter() - t1,
    )


def run(root, stage, dest, which):
    files = json.loads((root / "index.json").read_text())
    t0 = time.perf_counter()
    stats = {}
    for path in sorted(stage.glob("*/*/images.bin")):
        key = path.parents[1].name + "_" + path.parent.name
        if which and path.parents[1].name not in which:
            continue
        r = pc.Reconstruction(path.parent)
        vv, pts = views_of(r, files)
        temp = dest / key
        temp.mkdir(exist_ok=True, parents=True)
        (temp / "poses.json").write_text(
            json.dumps([{k: a for k, a in v.items() if k != "ids"} for v in vv])
        )
        t = time.perf_counter()
        try:
            item = scan(vv, pts, root / "images", temp)
            item.update(
                views=len(vv),
                registered=r.num_reg_images(),
                error=r.compute_mean_reprojection_error(),
                elapsed=time.perf_counter() - t,
            )
            stats[key] = item
            print(
                key,
                {k: round(v, 3) for k, v in item.items()},
                round(time.perf_counter() - t0, 2),
                flush=True,
            )
        except (ValueError, RuntimeError) as ex:
            stats[key] = dict(views=len(vv), failed=str(ex))
            print("skipped", key, ex, flush=True)
        (temp / "stat.json").write_text(json.dumps(stats[key], indent=1))
    return stats
