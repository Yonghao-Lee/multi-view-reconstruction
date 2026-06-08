"""Structure from Motion: two-view reconstruction and bundle adjustment.

`two_view_reconstruct` chains the whole pipeline together — eight-point F,
essential matrix, pose recovery, triangulation — into a single call. Bundle
adjustment then jointly refines camera poses and 3D points by minimizing the
total reprojection error with a sparse non-linear least-squares solver.
"""

import cv2
import numpy as np
from scipy.optimize import least_squares

from .eight_point import normalized_eight_point_alg
from .reconstruction import (
    compute_essential_matrix,
    estimate_initial_RT,
    find_best_RT,
    get_identity_projection_matrix,
    get_local_projection_matrix,
    triangulate,
)


def two_view_reconstruct(pts1: np.ndarray, pts2: np.ndarray, K: np.ndarray):
    """Reconstruct relative pose and 3D structure from two views.

    Args:
        pts1, pts2: (N, 2) corresponding image points.
        K: 3x3 camera intrinsics.
    Returns:
        (R, t, points3D) — the second camera's pose relative to the first
        (up to a global scale) and the triangulated (N, 3) point cloud.
    """
    F = normalized_eight_point_alg(pts1, pts2)
    E = compute_essential_matrix(K, F)
    R_candidates, t_candidates = estimate_initial_RT(E)

    # cv2.triangulatePoints wants 2xN inputs.
    pts1_T = pts1.T.astype(np.float64)
    pts2_T = pts2.T.astype(np.float64)

    R, t = find_best_RT(R_candidates, t_candidates, pts1_T, pts2_T, K)

    P1 = get_identity_projection_matrix(K)
    P2 = get_local_projection_matrix(K, R, t)
    points3D = triangulate(P1, P2, pts1_T, pts2_T)

    return R, t, points3D


def reprojection_error(params, camera_indices, point_indices, observed_2d, K):
    """Residuals for bundle adjustment: projected minus observed 2D points.

    `params` packs all camera extrinsics (6 per camera: a Rodrigues rotation
    vector followed by a translation) and then all 3D points, flattened.
    """
    n_cameras = np.max(camera_indices) + 1
    camera_params = params[:n_cameras * 6].reshape((n_cameras, 6))
    points_3d = params[n_cameras * 6:].reshape((-1, 3))

    projected_2d = np.zeros_like(observed_2d)
    for i in range(len(observed_2d)):
        cam = camera_params[camera_indices[i]]
        pt = points_3d[point_indices[i]]
        rvec, tvec = cam[:3], cam[3:]
        proj_pt, _ = cv2.projectPoints(pt.reshape(1, 1, 3), rvec, tvec, K, None)
        projected_2d[i] = proj_pt.ravel()

    return (projected_2d - observed_2d).ravel()


def bundle_adjustment(camera_params, points_3d, camera_indices, point_indices,
                      observed_2d, K, verbose=0):
    """Jointly refine camera poses and 3D points by minimizing reprojection error.

    Args:
        camera_params: (n_cameras, 6) initial extrinsics (rvec, tvec per camera).
        points_3d: (n_points, 3) initial structure.
        camera_indices, point_indices: which camera/point each observation refers to.
        observed_2d: (n_obs, 2) measured image points.
        K: camera intrinsics.
    Returns:
        (optimized_camera_params, optimized_points_3d).
    """
    n_cameras = camera_params.shape[0]
    n_points = points_3d.shape[0]
    x0 = np.hstack((camera_params.ravel(), points_3d.ravel()))

    res = least_squares(
        reprojection_error, x0,
        verbose=verbose, x_scale='jac', ftol=1e-4, method='trf',
        args=(camera_indices, point_indices, observed_2d, K),
    )

    opt = res.x
    optimized_camera_params = opt[:n_cameras * 6].reshape((n_cameras, 6))
    optimized_points_3d = opt[n_cameras * 6:].reshape((n_points, 3))
    return optimized_camera_params, optimized_points_3d
