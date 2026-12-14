from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import xarray as xr
from scipy import sparse


class Interval(NamedTuple):
    """Half-open index range [start, stop)."""

    start: int
    stop: int

    def overlaps(self, other: "Interval") -> bool:
        return self.start < other.stop and other.start < self.stop


class Box(NamedTuple):
    y: Interval
    x: Interval


def global_index(coordinates, origin, step, atol):
    float_index = (coordinates.to_numpy() - origin) / step
    int_index = np.rint(float_index).astype(int)
    if not np.allclose(float_index, int_index, rtol=0.0, atol=atol):
        raise ValueError("Submodels do not share a common coordinate system")
    if np.unique(int_index).size != int_index.size:
        raise ValueError("Duplicate coordinates within a submodel")
    return int_index


@dataclass(frozen=True)
class GlobalGrid:
    y: np.ndarray
    x: np.ndarray
    iy: list[np.ndarray]  # per submodel: row positions on the global grid
    ix: list[np.ndarray]  # per submodel: column positions on the global grid
    flat_indices: list[
        np.ndarray
    ]  # per submodel: C-order flat positions, matches da.values.ravel()
    boxes: list[Box]
    counts: np.ndarray  # (ny, nx): number of submodels covering each cell

    @classmethod
    def from_submodels(
        cls, das: list[xr.DataArray], atol: float = 1e-6
    ) -> "GlobalGrid":
        """Global (y, x) grid spanning all submodels; gaps become uncovered cells."""
        sample = das[0]
        x0 = float(sample["x"][0])
        y0 = float(sample["y"][0])
        dx = float(sample["x"][1]) - x0
        dy = float(sample["y"][1]) - y0

        iys = [global_index(da["y"], y0, dy, atol) for da in das]
        ixs = [global_index(da["x"], x0, dx, atol) for da in das]
        jy = min(i.min() for i in iys)
        jx = min(i.min() for i in ixs)
        ny = max(i.max() for i in iys) - jy + 1
        nx = max(i.max() for i in ixs) - jx + 1
        iys = [i - jy for i in iys]
        ixs = [i - jx for i in ixs]
        flat_indices = [
            np.ravel_multi_index(np.ix_(iy, ix), (ny, nx)).ravel()
            for iy, ix in zip(iys, ixs)
        ]
        boxes = [
            Box(
                y=Interval(int(iy.min()), int(iy.max()) + 1),
                x=Interval(int(ix.min()), int(ix.max()) + 1),
            )
            for iy, ix in zip(iys, ixs)
        ]
        counts = np.bincount(np.concatenate(flat_indices), minlength=ny * nx).reshape(
            ny, nx
        )
        return cls(
            y=y0 + dy * np.arange(jy, jy + ny),
            x=x0 + dx * np.arange(jx, jx + nx),
            iy=iys,
            ix=ixs,
            flat_indices=flat_indices,
            counts=counts,
            boxes=boxes,
        )

    @property
    def shape(self) -> tuple[int, int]:
        return self.y.size, self.x.size

    @property
    def size(self) -> int:
        return self.y.size * self.x.size


def _ramp(t: np.ndarray, smooth: bool) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t) if smooth else t


def linear_taper(
    positions: np.ndarray,
    start: int,
    stop: int,
    intervals: list[tuple[int, int]],
    smooth: bool = False,
) -> np.ndarray:
    """
    1-D taper on [start, stop) with overlap widths inferred from neighbours.

    ``intervals`` are the [a, b) ranges of neighbouring submodels along this
    axis. A side without a partially overlapping neighbour (global boundary,
    gap, or a neighbour sharing the same edge) is not tapered. Positions are
    cell indices; the +0.5 measures from the cell face to the cell centre, so
    the ramp is symmetric and two mirrored ramps sum to exactly 1.
    """
    left = max((b - start for a, b in intervals if a < start < b < stop), default=0)
    right = max((stop - a for a, b in intervals if start < a < stop < b), default=0)

    taper = np.ones(positions.size, dtype=float)
    if left:
        taper *= _ramp((positions - start + 0.5) / left, smooth)
    if right:
        taper *= _ramp((stop - positions - 0.5) / right, smooth)
    return taper


def compute_blending_weights(
    actives: list[xr.DataArray],
    grid: GlobalGrid,
    smooth: bool = False,
) -> list[np.ndarray]:
    """
    Flat per-submodel blend weights summing to one on the active cells.

    The raw weight is a product of 1-D tapers (bilinear blending). Overlap
    widths are inferred per side from the neighbouring bounding boxes; only
    submodels whose boxes overlap along the other axis count as neighbors.
    For a regular tiling the raw weights already sum to 1; the normalisation
    handles irregular layouts just in case.

    ``smooth=True`` uses a smoothstep instead of a linear ramp.
    """
    boxes = grid.boxes

    raws = []
    for i, (a, iy, ix) in enumerate(zip(actives, grid.iy, grid.ix)):
        box = boxes[i]
        others = [b for j, b in enumerate(boxes) if j != i]
        x_intervals = [b.x for b in others if b.y.overlaps(box.y)]
        y_intervals = [b.y for b in others if b.x.overlaps(box.x)]
        rx = linear_taper(ix, box.x.start, box.x.stop, x_intervals, smooth)
        ry = linear_taper(iy, box.y.start, box.y.stop, y_intervals, smooth)
        raws.append((np.outer(ry, rx) * a.transpose("y", "x").to_numpy()).ravel())

    total = np.bincount(
        np.concatenate(grid.flat_indices), np.concatenate(raws), minlength=grid.size
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        result = [
            np.where(total[f] > 0.0, r / total[f], 0.0)
            for r, f in zip(raws, grid.flat_indices)
        ]
    return result


def compute_layer_weights(heads, blending_weights, grid):
    """
    Per-submodel (layer, cell) weights, renormalised per layer over the
    submodels that have a valid head there. Also returns where any is valid.
    """
    nlayer = heads[0].sizes["layer"]
    raw = [
        np.where(np.isfinite(_stack(h, f.size)), w, 0.0)
        for h, w, f in zip(heads, blending_weights, grid.flat_indices)
    ]
    total = np.zeros((nlayer, grid.size))
    for r, f in zip(raw, grid.flat_indices):
        total[:, f] += r
    covered = total > 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        weights = [
            np.where(covered[:, f], r / total[:, f], 0.0)
            for r, f in zip(raw, grid.flat_indices)
        ]
    return weights, covered


def _stack(da: xr.DataArray, ncell: int) -> np.ndarray:
    """(layer, y, x[, observation]) -> (layer, ncell[, observation])."""
    v = da.to_numpy()
    return v.reshape(v.shape[0], ncell, *v.shape[3:])


def merge_observations(surrogates):
    """Union of global observation IDs, checked for consistent reference values."""
    ids = [s["observation"].to_numpy() for s in surrogates]
    all_ids = np.concatenate(ids)
    observation_ids, first, inverse = np.unique(
        all_ids, return_index=True, return_inverse=True
    )
    values = np.concatenate([s["observation_reference"].to_numpy() for s in surrogates])
    observation_reference = values[first]
    mismatch = ~np.isclose(values, observation_reference[inverse], equal_nan=True)
    if mismatch.any():
        bad = np.unique(all_ids[mismatch])
        raise ValueError(f"Inconsistent observation_reference for observations {bad}")

    columns = np.split(inverse, np.cumsum([i.size for i in ids])[:-1])
    observation_reference = xr.DataArray(
        observation_reference,
        coords={"observation": observation_ids},
        dims="observation",
    )
    return observation_reference, columns


def accumulate_data(data, weights, covered, grid) -> xr.DataArray:
    out = np.zeros(covered.shape)
    for da, w, f in zip(data, weights, grid.flat_indices):
        out[:, f] += np.where(w > 0.0, _stack(da, f.size), 0.0) * w
    return xr.DataArray(
        data=np.where(covered, out, np.nan).reshape(-1, *grid.shape),
        coords={"layer": data[0]["layer"], "y": grid.y, "x": grid.x},
        dims=("layer", "y", "x"),
        name=data[0].name,
    )


def accumulate_sensitivity(surrogates, layer_weights, columns, grid, n_obs):
    """
    Blend per-submodel sensitivities into one CSR matrix.

    Returns
    -------
    sparse.csr_matrix of shape (nlayer * ny * nx, n_observation)
        Rows are (layer, y, x) in C order on the global grid; columns follow
        ``observation_reference``.
    """
    nlayer = surrogates[0].sizes["layer"]
    rows, cols, data = [], [], []
    for s, weight, flat, column in zip(
        surrogates, layer_weights, grid.flat_indices, columns
    ):
        S = _stack(s["weights"].transpose("layer", "y", "x", "observation"), flat.size)
        S = np.nan_to_num(S) * weight[:, :, None]
        layer, cell, observation = np.nonzero(S)
        rows.append(layer * grid.size + flat[cell])
        cols.append(column[observation])
        data.append(S[layer, cell, observation])

    return sparse.coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(nlayer * grid.size, n_obs),
    ).tocsr()  # sums contributions from overlapping submodels


def merge_surrogates(
    surrogates: list[xr.Dataset], smooth: bool = False, atol: float = 1e-6
) -> xr.Dataset:
    heads = [s["head_reference"].transpose("layer", "y", "x") for s in surrogates]
    grid = GlobalGrid.from_submodels(heads, atol)
    blending_weights = compute_blending_weights(
        [h.notnull().any("layer") for h in heads], grid, smooth
    )
    layer_weights, covered = compute_layer_weights(heads, blending_weights, grid)
    head_reference = accumulate_data(heads, layer_weights, covered, grid)
    observation_reference, columns = merge_observations(surrogates)
    W = accumulate_sensitivity(
        surrogates, layer_weights, columns, grid, observation_reference.size
    )
    return xr.Dataset(
        {
            "head_reference": head_reference,
            "observation_reference": observation_reference,
            "weights_indices": ("nnz", W.indices),
            "weights_indptr": ("indptr", W.indptr),
            "weights_data": ("nnz", W.data),
        }
    )


def merge_submodel_data(data: list[xr.DataArray], smooth: bool = False, atol=1e-6):
    has_layer = "layer" in data[0].dims
    if not has_layer:
        data = [da.expand_dims("layer") for da in data]

    grid = GlobalGrid.from_submodels(data, atol)
    blending_weights = compute_blending_weights(
        [da.notnull().any("layer") for da in data], grid, smooth
    )
    layer_weights, covered = compute_layer_weights(data, blending_weights, grid)
    merged = accumulate_data(data, layer_weights, covered, grid)
    if has_layer:
        return merged
    else:
        return merged.squeeze("layer", drop=True)
