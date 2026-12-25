"""Initialisation file for all the algorithms contained in MSAF."""
from . import cbm, cc, cnmf, cnn, fmc2d, foote, olda, scluster, sf, siplca, vmo
from .interface import (
    BoundaryMixin,
    HierarchicalMixin,
    LabelMixin,
    SegmenterInterface,
    algorithms_registry,
    get_algorithm,
)

__all__ = [
    "cc",
    "cnmf",
    "cnn",
    "fmc2d",
    "foote",
    "olda",
    "scluster",
    "sf",
    "siplca",
    "vmo",
    "cbm",
    "BoundaryMixin",
    "HierarchicalMixin",
    "LabelMixin",
    "SegmenterInterface",
    "algorithms_registry",
    "get_algorithm",
]
