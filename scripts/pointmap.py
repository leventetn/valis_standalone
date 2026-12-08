"""Point maps: the one format in which every registration of this workflow is stored and applied.

A point map is a regular grid of points on a source image (`node_um` apart, first node at `origin_um`) together with the
position of every node on a target image. Positions are µm of the image they belong to (see images.py). Positions between
nodes are interpolated linearly. Needs only numpy and scipy, so maps made with VALIS can be used anywhere.
"""
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates


class PointMap:
    def __init__(self, xy, node_um, origin_um=(0.0, 0.0), source="", target=""):
        self.xy = np.asarray(xy, np.float32)  # (ny, nx, 2): x, y on the target, µm
        self.node_um = float(node_um)
        self.origin_um = np.asarray(origin_um, float)  # x, y of node [0, 0] on the source, µm
        self.source, self.target = str(source), str(target)

    @classmethod
    def load(cls, file):
        with np.load(file) as f:
            return cls(f["xy"], f["node_um"], f["origin_um"], f["source"], f["target"])

    def save(self, file):
        Path(file).parent.mkdir(parents=True, exist_ok=True)
        np.savez(file, xy=self.xy, node_um=self.node_um, origin_um=self.origin_um, source=self.source, target=self.target)

    def nodes(self, rows=slice(None)):
        """Source positions (µm) of the nodes in `rows`, (n, 2)."""
        ny, nx = self.xy.shape[:2]
        ys, xs = np.meshgrid(np.arange(ny)[rows], np.arange(nx), indexing="ij")
        return np.c_[self.origin_um[0] + xs.ravel() * self.node_um, self.origin_um[1] + ys.ravel() * self.node_um]

    def __call__(self, points_um):
        """Map (n, 2) source positions (µm) to the target (µm). Outside the grid, or next to a node without a value: NaN."""
        points_um = np.asarray(points_um, float)
        where = [(points_um[:, 1] - self.origin_um[1]) / self.node_um, (points_um[:, 0] - self.origin_um[0]) / self.node_um]
        return np.stack([map_coordinates(self.xy[..., i], where, order=1, mode="constant", cval=np.nan) for i in range(2)], axis=1)

    def then(self, other):
        """This map followed by `other`, on the grid of this map (for chains: A -> B, then B -> C)."""
        return PointMap(other(self.xy.reshape(-1, 2)).reshape(self.xy.shape), self.node_um, self.origin_um, self.source, other.target)

    def fit_affine(self):
        """Least-squares affine through all nodes with a value: 3 x 3 matrix, target = M @ (x, y, 1)."""
        target = self.xy.reshape(-1, 2).astype(float)
        keep = np.isfinite(target).all(axis=1)
        solution = np.linalg.lstsq(np.c_[self.nodes()[keep], np.ones(keep.sum())], target[keep], rcond=None)[0]
        return np.vstack([solution.T, [0, 0, 1]])

    def inverse(self, extent_um, node_um=None, iterations=40, rows_per_chunk=200):
        """The map in the other direction (target -> source) on a grid over extent_um = (x0, y0, x1, y1) of the target.
        Each node is solved by fixed-point iteration from the inverse of the fitted affine. Nodes where the iteration
        leaves the map stay NaN. Computed in chunks of rows, so a whole slide fits in memory."""
        node_um = node_um or self.node_um
        affine = self.fit_affine()
        linear_inverse = np.linalg.inv(affine[:2, :2])
        x0, y0, x1, y1 = extent_um
        nx, ny = int(np.ceil((x1 - x0) / node_um)) + 1, int(np.ceil((y1 - y0) / node_um)) + 1
        out = PointMap(np.full((ny, nx, 2), np.nan, np.float32), node_um, (x0, y0), self.target, self.source)
        for top in range(0, ny, rows_per_chunk):
            rows = slice(top, min(top + rows_per_chunk, ny))
            target = out.nodes(rows)
            guess = (target - affine[:2, 2]) @ linear_inverse.T
            for _ in range(iterations):
                guess -= np.nan_to_num(self(guess) - target) @ linear_inverse.T
            guess[~np.isfinite(self(guess)).all(axis=1)] = np.nan
            out.xy[rows] = guess.reshape(-1, nx, 2)
        return out


def affine_apply(matrix, points_um):
    return np.asarray(points_um, float) @ np.asarray(matrix)[:2, :2].T + np.asarray(matrix)[:2, 2]
