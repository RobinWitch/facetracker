"""Typed array bundles exchanged between stages of an offline run."""

import numpy as np


def read_arrays(path, *names):
    """Materialize selected arrays and close the archive immediately."""
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in names or data.files}
