"""Multi-View 3D Reconstruction.

A from-scratch implementation of classical multi-view geometry: camera
calibration, the (normalized) eight-point algorithm, epipolar geometry and
image rectification, essential-matrix pose recovery, triangulation, and bundle
adjustment.

The heavy lifting (SVDs, projections, homographies, the cheirality check) is
written directly on top of NumPy / SciPy; OpenCV is used for feature matching
and the calibration/triangulation primitives.
"""

from . import calibration, eight_point, rectification, reconstruction, sfm

__all__ = ["calibration", "eight_point", "rectification", "reconstruction", "sfm"]
