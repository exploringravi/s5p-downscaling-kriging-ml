"""
kriging.py

Interpolation of a coarse field to finer pixels, without predictors.

to_fine        bilinear interpolation between coarse cell centres
ATPK           area-to-point ordinary kriging (Kyriakidis, 2004), Equation 2:
               exponential point covariance without nugget, 5 x 5 coarse cells
emp_variogram  empirical variogram of the coarse cells by lag vector
fit_range      range of the point covariance whose regularised block
               variogram fits the empirical one best
block_grid     coarse cells as a 2D array
"""
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt

R = 2  # neighbourhood half-width in coarse cells


def to_fine(cell_vals, cx, cy, fx, fy, ds):
    """Bilinear interpolation of a coarse cell field to fine pixel centres.
    Empty cells take the nearest valid cell first, so edges stay defined."""
    x0, y0 = cx.min(), cy.min()
    g = np.full((cx.max() - x0 + 1, cy.max() - y0 + 1), np.nan)
    g[cx - x0, cy - y0] = cell_vals
    bad = np.isnan(g)
    if bad.all():
        return np.full(len(fx), np.nan)
    if bad.any():
        idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
        g = g[tuple(idx)]
    xs = (np.arange(g.shape[0]) + x0 + 0.5) * ds
    ys = (np.arange(g.shape[1]) + y0 + 0.5) * ds
    f = RegularGridInterpolator((xs, ys), g, bounds_error=False, fill_value=None)
    return f(np.column_stack([fx, fy]))



class ATPK:
    def __init__(self, factor):
        self.n = factor
        self.u = (np.arange(factor) + 0.5) / factor  # point positions in block units

    def _cov(self, h):
        return np.exp(-h / self.a)

    def set_range(self, a):
        """a in block units."""
        self.a = a
        n, u = self.n, self.u
        px, py = np.meshgrid(u, u, indexing="ij")
        px, py = px.ravel(), py.ravel()
        L = 2 * R
        self.cbb = np.zeros((2 * L + 1, 2 * L + 1))
        for dx in range(-L, L + 1):
            for dy in range(-L, L + 1):
                hx = dx + px[:, None] - px[None, :]
                hy = dy + py[:, None] - py[None, :]
                self.cbb[dx + L, dy + L] = self._cov(np.hypot(hx, hy)).mean()
        self.cpb = np.zeros((n, n, 2 * R + 1, 2 * R + 1))
        for i in range(n):
            for j in range(n):
                for dx in range(-R, R + 1):
                    for dy in range(-R, R + 1):
                        h = np.hypot(dx + px - u[i], dy + py - u[j])
                        self.cpb[i, j, dx + R, dy + R] = self._cov(h).mean()
        self.cache = {}

    def gamma_block(self, lags_x, lags_y):
        L = 2 * R
        c0 = self.cbb[L, L]
        out = []
        for dx, dy in zip(lags_x, lags_y):
            if abs(dx) <= L and abs(dy) <= L:
                out.append(c0 - self.cbb[dx + L, dy + L])
            else:
                px, py = np.meshgrid(self.u, self.u, indexing="ij")
                px, py = px.ravel(), py.ravel()
                h = np.hypot(dx + px[:, None] - px[None, :], dy + py[:, None] - py[None, :])
                out.append(c0 - self._cov(h).mean())
        return np.array(out)

    def weights(self, si, sj, mask):
        key = (si, sj, mask.tobytes())
        w = self.cache.get(key)
        if w is not None:
            return w
        offs = np.argwhere(mask) - R  # (k, 2)
        k = len(offs)
        L = 2 * R
        A = np.ones((k + 1, k + 1))
        A[k, k] = 0
        d = offs[:, None, :] - offs[None, :, :]
        A[:k, :k] = self.cbb[d[..., 0] + L, d[..., 1] + L]
        b = np.ones(k + 1)
        b[:k] = self.cpb[si, sj, offs[:, 0] + R, offs[:, 1] + R]
        w = np.linalg.solve(A, b)[:k]
        self.cache[key] = w
        return w

    def predict(self, grid, x0, y0, cx, cy, sx, sy):
        """grid: 2D array of block values (nan = missing), origin (x0, y0).
        Returns predictions at pixels in block (cx, cy) with sub-position (sx, sy)."""
        G = np.pad(grid, R, constant_values=np.nan)
        out = np.full(len(cx), np.nan)
        gx, gy = cx - x0 + R, cy - y0 + R
        for idx in range(len(cx)):
            win = G[gx[idx] - R:gx[idx] + R + 1, gy[idx] - R:gy[idx] + R + 1]
            mask = np.isfinite(win)
            if mask.sum() == 0:
                continue
            w = self.weights(sx[idx], sy[idx], mask)
            out[idx] = w @ win[mask]
        return out


def emp_variogram(vals, cx, cy, maxlag=6):
    """Pooled variogram by integer lag vector, symmetric, lags up to maxlag."""
    x0, y0 = cx.min(), cy.min()
    g = np.full((cx.max() - x0 + 1, cy.max() - y0 + 1), np.nan)
    g[cx - x0, cy - y0] = vals
    sums, cnts = {}, {}
    for dx in range(0, maxlag + 1):
        for dy in range(-maxlag, maxlag + 1):
            if (dx == 0 and dy <= 0) or np.hypot(dx, dy) > maxlag:
                continue
            if dx >= g.shape[0] or abs(dy) >= g.shape[1]:
                continue
            a = g[dx:, max(dy, 0):g.shape[1] + min(dy, 0)]
            b = g[:g.shape[0] - dx, max(-dy, 0):g.shape[1] - max(dy, 0)]
            m = np.isfinite(a) & np.isfinite(b)
            if m.sum():
                sums[(dx, dy)] = ((a[m] - b[m]) ** 2).sum() / 2
                cnts[(dx, dy)] = m.sum()
    return sums, cnts


def fit_range(at, pooled):
    lags = list(pooled)
    lx = np.array([l[0] for l in lags])
    ly = np.array([l[1] for l in lags])
    gam = np.array([pooled[l][0] / pooled[l][1] for l in lags])
    wts = np.array([pooled[l][1] for l in lags], float)
    best = None
    for a in np.geomspace(0.2, 50, 40):
        at.set_range(a)
        gb = at.gamma_block(lx, ly)
        s = (wts * gb * gam).sum() / (wts * gb * gb).sum()
        sse = (wts * (gam - s * gb) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, a)
    at.set_range(best[1])
    return best[1]


def block_grid(vals, cx, cy):
    x0, y0 = cx.min(), cy.min()
    g = np.full((cx.max() - x0 + 1, cy.max() - y0 + 1), np.nan)
    g[cx - x0, cy - y0] = vals
    return g, x0, y0
