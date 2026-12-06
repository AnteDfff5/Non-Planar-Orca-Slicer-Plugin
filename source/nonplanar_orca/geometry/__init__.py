"""Geometry core: meshes, rasters and polylines (numpy + shapely, no Orca)."""

from .mesh import Mesh, MeshSlicer, PlaneSectioner, SolidColumns, as_multipolygon, make_box, make_cylinder, make_dome
from .raster import Grid, rasterize, sample

__all__ = ["Mesh", "MeshSlicer", "PlaneSectioner", "SolidColumns", "as_multipolygon", "make_box", "make_cylinder",
           "make_dome", "Grid", "rasterize", "sample"]
