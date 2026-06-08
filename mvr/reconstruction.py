"""Two-view pose recovery and triangulation.

From a fundamental matrix and a calibrated camera we form the essential matrix,
decompose it into the four candidate (R, t) camera motions, and disambiguate
them with a cheirality check (the true motion is the one for which triangulated
points lie in front of both cameras). The recovered projection matrices are then
used to triangulate a 3D point cloud.
"""

from typing import List, Tuple

import cv2
import numpy as np


def parse_matches(keypoints1: List["cv2.KeyPoint"],
                  keypoints2: List["cv2.KeyPoint"],
                  good_matches: List["cv2.DMatch"]) -> Tuple[np.ndarray, np.ndarray]:
    """Convert OpenCV matches into two arrays of corresponding (x, y) points."""
    points1 = np.float32([keypoints1[m.queryIdx].pt for m in good_matches])
    points2 = np.float32([keypoints2[m.trainIdx].pt for m in good_matches])
    return points1, points2


def recover_fundamental_matrix(kp1, kp2, good_matches
                               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Robustly estimate F from matches with RANSAC.

    Returns:
        (F, inlier_mask, pts1, pts2) where pts1/pts2 are the matched points.
    """
    pts1, pts2 = parse_matches(kp1, kp2, good_matches)
    F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 1.0, 0.99)
    return F, mask, pts1, pts2


def get_inliers(mask: np.ndarray, pts1: np.ndarray, pts2: np.ndarray
                ) -> Tuple[np.ndarray, np.ndarray]:
    """Keep only the RANSAC inliers and return them as 2xN arrays."""
    inlier_pts1 = pts1[mask.ravel() == 1]
    inlier_pts2 = pts2[mask.ravel() == 1]
    return inlier_pts1.reshape(-1, 2).T, inlier_pts2.reshape(-1, 2).T


def compute_essential_matrix(camera_matrix: np.ndarray,
                             fundamental_matrix: np.ndarray) -> np.ndarray:
    """Form the essential matrix E = K^T F K from a calibrated camera."""
    return camera_matrix.T @ fundamental_matrix @ camera_matrix


def estimate_initial_RT(E: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Decompose E into its two candidate rotations and two translations.

    The four (R, t) combinations are the classic Hartley-Zisserman solutions; the
    correct one is selected later by `find_best_RT`. Each R is forced to be a
    proper rotation (det = +1).
    """
    U, _, Vt = np.linalg.svd(E)
    W = np.array([[0, -1, 0],
                  [1, 0, 0],
                  [0, 0, 1]])

    R1 = U @ W @ Vt
    R2 = U @ W.T @ Vt
    if np.linalg.det(R1) < 0:
        R1 = -R1
    if np.linalg.det(R2) < 0:
        R2 = -R2

    T1 = U[:, 2].reshape(3, 1)
    T2 = -T1
    return [R1, R2], [T1, T2]


def get_identity_projection_matrix(camera_matrix: np.ndarray) -> np.ndarray:
    """Projection matrix for the reference camera at the origin: K [I | 0]."""
    return camera_matrix @ np.hstack((np.eye(3), np.zeros((3, 1))))


def get_local_projection_matrix(camera_matrix: np.ndarray,
                                R: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Projection matrix for a camera at pose (R, T): K [R | T]."""
    return camera_matrix @ np.hstack((R, T))


def find_best_RT(candidate_Rs: List[np.ndarray], candidate_ts: List[np.ndarray],
                 inlier_pts1: np.ndarray, inlier_pts2: np.ndarray,
                 camera_matrix: np.ndarray):
    """Pick the (R, T) that places the most triangulated points in front of both
    cameras (the cheirality / positive-depth test).

    Args:
        candidate_Rs, candidate_ts: the four candidates from `estimate_initial_RT`.
        inlier_pts1, inlier_pts2: 2xN matched image points.
        camera_matrix: intrinsics K.
    Returns:
        The best (R, T).
    """
    P1 = camera_matrix @ np.hstack((np.eye(3), np.zeros((3, 1))))

    best_count = 0
    best_R = best_T = None
    for R in candidate_Rs:
        for T in candidate_ts:
            P2 = camera_matrix @ np.hstack((R, T))

            pts4D = cv2.triangulatePoints(P1, P2, inlier_pts1, inlier_pts2)
            pts3D = pts4D / pts4D[3, :]

            depth_cam1 = pts3D[2, :] > 0                       # in front of camera 1
            pts3D_cam2 = R @ pts3D[:3, :] + T
            depth_cam2 = pts3D_cam2[2, :] > 0                  # in front of camera 2

            valid_points = np.sum(depth_cam1 & depth_cam2)
            if valid_points > best_count:
                best_count = valid_points
                best_R, best_T = R, T

    return best_R, best_T


def triangulate(P1: np.ndarray, P2: np.ndarray,
                pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    """Triangulate matched 2xN points into an (N, 3) Euclidean point cloud."""
    pts4D = cv2.triangulatePoints(P1, P2, pts1, pts2)
    return (pts4D[:3] / pts4D[3]).T


def show_points_matplotlib(points3D: np.ndarray) -> None:
    """Quick 3D scatter plot of a reconstructed point cloud."""
    import matplotlib.pyplot as plt
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(points3D[:, 0], points3D[:, 1], points3D[:, 2], c='r', marker='o', s=5)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    plt.show()
