"""The eight-point algorithm and epipolar geometry.

Given >= 8 point correspondences between two images, estimate the fundamental
matrix F such that  x2^T F x1 = 0  for every matching pair (x1, x2). Two
variants are implemented: the plain linear least-squares solution and the
normalized (Hartley) version, which conditions the points first and is far more
numerically stable. The remaining helpers turn F into epipolar lines and
measure how well points lie on the lines predicted by their partners.
"""

import numpy as np
from PIL import Image, ImageDraw


def lstsq_eight_point_alg(points1: np.ndarray, points2: np.ndarray) -> np.ndarray:
    """Estimate F by linear least squares (the raw eight-point algorithm).

    Each correspondence contributes one row to a homogeneous system Wf = 0; the
    solution is the right-singular vector of W with the smallest singular value.
    F is then projected onto the rank-2 manifold (a valid F is singular).

    Args:
        points1: (N, 2) points in image 1.
        points2: (N, 2) matching points in image 2.
    Returns:
        The 3x3 fundamental matrix with (points2)^T F (points1) = 0.
    """
    u = points1[:, 0]
    v = points1[:, 1]
    u_prime = points2[:, 0]
    v_prime = points2[:, 1]

    # Build the N x 9 constraint matrix from the epipolar constraint.
    W = np.column_stack([
        u_prime * u, u_prime * v, u_prime,
        v_prime * u, v_prime * v, v_prime,
        u, v, np.ones_like(u)
    ])

    # The solution is the null space of W (smallest singular vector).
    _, _, Vt = np.linalg.svd(W)
    F = Vt[-1, :].reshape(3, 3)

    # Enforce rank 2 by zeroing the smallest singular value of F.
    U_f, S_f, Vt_f = np.linalg.svd(F)
    S_f[-1] = 0
    F_rank2 = U_f @ np.diag(S_f) @ Vt_f

    return F_rank2


def normalized_eight_point_alg(points1: np.ndarray, points2: np.ndarray) -> np.ndarray:
    """Estimate F with Hartley normalization for numerical stability.

    Each point set is translated to have zero mean and scaled so its mean squared
    distance to the origin is 2; F is estimated on the conditioned points and
    then de-normalized. This conditioning is what makes the eight-point algorithm
    usable on real pixel coordinates.

    Args:
        points1: (N, 2) points in image 1.
        points2: (N, 2) matching points in image 2.
    Returns:
        The 3x3 fundamental matrix with (points2)^T F (points1) = 0.
    """
    def get_normalization_matrix(pts: np.ndarray) -> np.ndarray:
        mu_x = np.mean(pts[:, 0])
        mu_y = np.mean(pts[:, 1])

        x_shifted = pts[:, 0] - mu_x
        y_shifted = pts[:, 1] - mu_y

        mean_sq_dist = np.mean(x_shifted ** 2 + y_shifted ** 2)
        scale = np.sqrt(2.0 / mean_sq_dist)

        # Similarity transform: translate to centroid, then isotropic scale.
        return np.array([
            [scale, 0, -scale * mu_x],
            [0, scale, -scale * mu_y],
            [0, 0, 1],
        ])

    T1 = get_normalization_matrix(points1)
    T2 = get_normalization_matrix(points2)

    pts1_h = np.column_stack([points1[:, 0], points1[:, 1], np.ones(points1.shape[0])])
    pts2_h = np.column_stack([points2[:, 0], points2[:, 1], np.ones(points2.shape[0])])

    norm_pts1 = (T1 @ pts1_h.T).T
    norm_pts2 = (T2 @ pts2_h.T).T

    F_norm = lstsq_eight_point_alg(norm_pts1, norm_pts2)

    # De-normalize back to the original pixel coordinates.
    return T2.T @ F_norm @ T1


def compute_epipolar_lines(points: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Map points in one image to their epipolar lines in the other.

    The epipolar line of a point p is l = F p in homogeneous form (a, b, c);
    we return it as the slope-intercept pair (m, b) for easy plotting.

    Args:
        points: (N, 2) or (N, 3) points.
        F: the fundamental matrix relating the two views.
    Returns:
        (N, 2) array of (slope, intercept) line parameters.
    """
    pts_2d = points[:, :2]
    ones = np.ones((pts_2d.shape[0], 1))
    points_h = np.hstack((pts_2d, ones))

    lines_abc = (F @ points_h.T).T
    A = lines_abc[:, 0]
    B = lines_abc[:, 1]
    C = lines_abc[:, 2]

    m = -A / B
    b = -C / B
    return np.column_stack([m, b])


def compute_distance_to_epipolar_lines(points1: np.ndarray,
                                       points2: np.ndarray,
                                       F: np.ndarray) -> float:
    """Mean distance from each point to the epipolar line of its partner.

    This is the standard scalar quality metric for an estimated F: smaller is
    better. Points are expected in homogeneous (N, 3) form.
    """
    l = F.T.dot(points2.T)
    # Point-to-line distance |a x0 + b y0 + c| / sqrt(a^2 + b^2), averaged.
    return np.mean(
        np.abs(np.sum(l * points1.T, axis=0)) / np.sqrt(l[0, :] ** 2 + l[1, :] ** 2)
    )


# --------------------------------------------------------------------------- #
# Visualization helpers
# --------------------------------------------------------------------------- #
def draw_points(img: np.ndarray, points: np.ndarray,
                color: tuple = (0, 255, 0), radius: int = 5) -> np.ndarray:
    """Draw small circles at the given image points."""
    out = Image.fromarray(img)
    draw = ImageDraw.Draw(out)
    for pt in points:
        x, y = pt[0], pt[1]
        draw.ellipse([(x - radius, y - radius), (x + radius, y + radius)],
                     outline=color, width=2)
    return np.array(out)


def draw_lines(img: np.ndarray, lines: np.ndarray,
               color: tuple = (255, 0, 0), thickness: int = 3) -> np.ndarray:
    """Draw the (slope, intercept) lines across the full width of the image."""
    out = Image.fromarray(img)
    draw = ImageDraw.Draw(out)
    width = out.size[0]
    for (m, b) in lines:
        draw.line([(0, b), (width, m * width + b)], fill=color, width=thickness)
    return np.array(out)


def get_epipolar_img(img: np.ndarray, lines: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Overlay both epipolar lines and points on an image."""
    return draw_points(draw_lines(img, lines), points)
