"""
TODO: Time-varying (e.g. seasonal) surrogates.
  - Each period needs its own complete surrogate: head_reference,
    observation_reference and sensitivity come from one linearisation and
    must change together; never swap only the sensitivity.
  - We might simply use a lazy isel operation based on dt.month, repeating /
    forward filling.
  - Hopefully xarray's apply_ufunc can then be leveraged to handle most of the
    logic.
  - Piecewise-constant periods make heads jump at the switch dates. If that
    matters, we may blend neighbouring periods.
"""

import numpy as np
import xarray as xr
from scipy import sparse

from respighi.target import FittingTarget


class LinearInterpolationSurrogate:
    def __init__(
        self,
        head_reference: xr.DataArray,
        observation_reference: xr.DataArray,
        operator: np.ndarray | sparse.csr_matrix,
    ):
        self.head_reference = head_reference.copy()
        self.observation_reference = observation_reference.copy()
        self._operator = operator  # CSR or ndarray, rows (layer, y, x) in C order
        expected = (self.head_reference.size, self.observation_reference.size)
        if operator.shape != expected:
            raise ValueError(f"Operator shape {operator.shape}, expected {expected}")

    @classmethod
    def from_dataset(cls, dataset: xr.Dataset):
        head_size = dataset["head_reference"].size
        obs_size = dataset["observation_reference"].size
        # Weights may be present in dense form, or in CSR matrix form.
        datavars = set(dataset.data_vars)
        if (
            ("weights_data" in datavars)
            and ("weights_indices" in datavars)
            and ("weights_indptr" in datavars)
        ):
            operator = sparse.csr_matrix(
                (
                    dataset["weights_data"].to_numpy(),
                    dataset["weights_indices"].to_numpy(),
                    dataset["weights_indptr"].to_numpy(),
                ),
                shape=(head_size, obs_size),
            )
        elif "weights" in datavars:
            operator = (
                dataset["weights"]
                .transpose("layer", "y", "x", "observation")
                .to_numpy()
                .reshape(head_size, obs_size)
            )
        else:
            raise ValueError("Expected dense weights or CSR weights; check dataset.")
        return cls(
            head_reference=dataset["head_reference"],
            observation_reference=dataset["observation_reference"],
            operator=operator,
        )

    def _head_change(self, delta: np.ndarray) -> np.ndarray:
        """([time], observation) -> ([time,] layer, y, x)."""
        batch = delta.shape[:-1]
        change = (self._operator @ delta.reshape(-1, delta.shape[-1]).T).T
        return change.reshape(*batch, *self.head_reference.shape)

    def interpolate(self, observations: xr.DataArray) -> xr.DataArray:
        """
        observations: heads in physical units with an ``observation`` dim
        labelled by global ID, optionally with a ``time`` dim.
        """
        observed = observations.reindex(
            observation=self.observation_reference["observation"]
        )
        # In case of missing observation, compute a delta of 0:
        # we fill with the reference head.
        delta = (observed - self.observation_reference).fillna(0.0)
        head_change = xr.apply_ufunc(
            self._head_change,
            delta,
            input_core_dims=[["observation"]],
            output_core_dims=[list(self.head_reference.dims)],
            dask="parallelized",
            output_dtypes=[float],
            dask_gufunc_kwargs={"output_sizes": dict(self.head_reference.sizes)},
        )
        return (head_change + self.head_reference).rename("head")

    def interpolate_target(self, target: FittingTarget) -> xr.DataArray:
        """
        Debugging aid: interpolate from the target's current-step observations.

        Matches observations by position, so do not use it with a blended submodel surrogate.
        """
        observed = np.asarray(target.observed)
        if observed.size != self.observation_reference.size:
            raise ValueError(
                f"Target has {observed.size} observations, surrogate expects "
                f"{self.observation_reference.size}"
            )
        delta = np.nan_to_num(observed - self.observation_reference.to_numpy())
        head_change = (self._operator @ delta).reshape(self.head_reference.shape)
        return (self.head_reference + head_change).rename("head")

    @staticmethod
    def merge_surrogates(
        surrogates: list[xr.Datasets], smooth: bool = False, atol: float = 1e-6
    ) -> xr.Dataset:
        from respighi.composite_surrogate import merge_surrogates

        return merge_surrogates(surrogates, smooth, atol)
