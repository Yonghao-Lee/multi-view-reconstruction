# Multi-View 3D Reconstruction

Classical multi-view geometry, implemented from scratch on top of NumPy / SciPy
(OpenCV is used only for feature matching and the calibration/triangulation
primitives). The pipeline takes 2D point correspondences between images and
recovers both the camera motion and a 3D point cloud:

```
SIFT matches → fundamental matrix (eight-point) → essential matrix
            → pose recovery (R, t) → triangulation → bundle adjustment
```

<p align="center">
  <img src="assets/spin.gif" width="320" alt="Recovered 3D point cloud orbiting">
</p>

The GIF above is **not** a rendered model — it is a point cloud reconstructed by
this code from two synthetic camera views, then orbited.

## What's in here

| Module | Contents |
| --- | --- |
| `mvr/calibration.py` | Chessboard calibration (intrinsics + distortion) and a hand-written inverse-distortion undistort. |
| `mvr/eight_point.py` | The linear and **normalized** (Hartley) eight-point algorithms for the fundamental matrix, plus epipolar-line and residual-distance helpers. |
| `mvr/rectification.py` | Epipole computation, Hartley rectifying homographies, image warping, and SIFT matching. |
| `mvr/reconstruction.py` | Essential matrix, the four-fold pose decomposition, the cheirality (positive-depth) check, and triangulation. |
| `mvr/sfm.py` | `two_view_reconstruct` (the whole pipeline in one call) and bundle adjustment via sparse non-linear least squares. |

## The demo

`demo/synthetic_two_view.py` is fully self-contained — no data files required. It
builds a known 3D "house," projects it into two calibrated cameras (with a little
pixel noise), and feeds the correspondences through the exact same code path you
would use on real images. Because the ground truth is known, it aligns the result
(two-view SfM is defined only up to a global similarity) and reports the error:

```
$ python demo/synthetic_two_view.py
reconstructed 720 points | RMSE 0.0137 (0.33% of scene extent)
rotation error: 0.051 deg
```

![Epipolar geometry and reconstruction](assets/montage.png)

*Left/middle:* the two synthetic views with the matched points (green) and the
epipolar lines (red) predicted by the recovered fundamental matrix — every point
sits on its partner's line. *Right:* the recovered cloud (color) overlaid on the
ground truth (gray).

## Running it

```bash
python -m pip install -r requirements.txt
python demo/synthetic_two_view.py      # writes assets/spin.gif and assets/montage.png
```

## Notes

The algorithms here (eight-point, essential-matrix decomposition, Hartley
rectification, the cheirality check, bundle adjustment) are standard textbook
multi-view geometry — see Hartley & Zisserman, *Multiple View Geometry in
Computer Vision*. The implementations are my own, written originally as
university computer-vision coursework and repackaged here as a standalone library
with a synthetic demo (the course's scaffolding, data, and grading harness are
not included).

## License

MIT — see [LICENSE](LICENSE).
