"""CPU port of neural-depth agreement and triangle evidence. No GPU or model downloads."""
import cv2 as cv
import numpy as np
from base import o3
from sfm import read


def agree(depth_stack, neighbors, transforms, median, tol_scale=.032, required_min=1):
    n, h, w = depth_stack.shape
    y, x = np.indices((h, w), dtype='f')
    verified = np.zeros_like(depth_stack)
    for i, js in enumerate(neighbors):
        z = depth_stack[i]
        count = np.zeros((h, w), 'i')
        total = np.zeros_like(z)
        for j in js:
            m = transforms[i][j]
            gain = m[2, 0]*x + m[2, 1]*y + m[2, 2]
            d = gain*z + m[2, 3]
            u, v = [((row[0]*x+row[1]*y+row[2])*z+row[3])/np.maximum(d, 1e-7)
                    for row in m[:2]]
            valid = (z>0) & (d>0) & (gain>=.25) & (u>=0) & (v>=0) & (u<w-1) & (v<h-1)
            a,b = np.nonzero(valid)
            observed = depth_stack[j, (v[a,b]+.5).astype(int), (u[a,b]+.5).astype(int)]
            ok = (observed>0) & (abs(observed-d[a,b]) < np.maximum(.036*d[a,b], tol_scale*median))
            r,c = a[ok], b[ok]
            count[r,c] += 1
            total[r,c] += (observed[ok]-m[2, 3])/gain[r,c]
        good = count >= required_min
        verified[i,good] = (2*z[good]+total[good])/(count[good]+2)
    return verified


def hits(V, F, poses, dep, good):
    o = o3()
    scene = o.t.geometry.RaycastingScene()
    scene.add_triangles(o.core.Tensor(V.astype('f')), o.core.Tensor(F.astype('uint32')))
    h,w = dep.shape[1:]
    for i in good:
        p = poses[i]
        K = np.array(p['K'])
        K[:2] *= .5
        K[:2, 2] += .25
        rays = scene.create_rays_pinhole(o.core.Tensor(K), o.core.Tensor(np.array(p['T'])), w,h)
        hit = scene.cast_rays(rays)
        idx = hit['primitive_ids'].numpy()
        mask = idx < len(F)
        yield i, mask, idx[mask], hit['t_hit'].numpy()[mask], hit['primitive_uvs'].numpy()[mask]


class Renderer:
    def close(self):
        pass

    def votes(self, V, F, poses, dep, good, cell):
        stats = np.zeros((len(F), 8), 'f')
        for i, mask, idx, z, _ in hits(V, F, poses, dep, good):
            d = dep[i][mask].astype('f')
            def bins(ids):
                return np.bincount(ids, minlength=len(F))
            count = bins(idx)
            same = bins(idx[(d>0) & (abs(z-d)<np.maximum(.057*z,2.5*cell))])
            conflict = bins(idx[d>z+np.maximum(4.2*cell,.105*z)])
            stats[:, :4] += np.stack([count, same, conflict, bins(idx[z<cell*19])], axis=1)
            stats[:, 4] += count>0
            stats[:, 5] += (count>0) & (same>=.25*count)
            stats[:, 6] += (count>0) & (conflict>=.38*count)
            np.maximum(stats[:, 7], count, out=stats[:, 7])
        return stats

    def adjust(self, root, V, F, tex, canvas, poses, dep, good, cell, strength):
        # CPU variant uses depth-resolution rays and a single nearest texel per hit.
        h,w = dep.shape[1:]
        atlas = canvas.copy()
        sums = np.zeros((4096*4096,4),'f')
        for i, mask, idx, z, bc in hits(V, F, poses, dep, good):
            use = tex[idx,0,0]>=0
            if not use.any():
                continue
            uv = tex[idx[use]]
            u,v = bc[use].T
            xy = uv[:,0]+u[:,None]*(uv[:,1]-uv[:,0])+v[:,None]*(uv[:,2]-uv[:,0])
            x,y = xy.astype('i').T
            frame = read(root/'images'/poses[i]['name'])
            rgb = cv.resize(frame, (w,h), interpolation=cv.INTER_AREA)[mask][use]
            delta = rgb.astype('f')-canvas[y,x]
            d = dep[i][mask][use].astype('f')
            err = abs(d-z[use])/np.maximum(z[use],cell*22)
            wt = np.where(d<=0,.48,np.where(err<.06,1.,np.where(err<.12,.66,.28)))
            wt /= np.sqrt(1+(abs(delta).sum(1)/121)**2)
            pixel = y*4096+x
            for c in range(3):
                np.add.at(sums[:,c],pixel,wt*delta[:,c])
            np.add.at(sums[:,3],pixel,wt)
        ids = np.flatnonzero(sums[:,3]>.08)
        delta = sums[ids,:3]*strength/(.6+sums[ids,3:])
        flat = atlas.reshape(-1,3)
        flat[ids] = np.clip(np.rint(flat[ids]+delta.clip(-48,48)),0,255)
        # Keep the fused mesh colors for unprojected faces.
        return atlas, np.zeros((len(V),4),'f')
