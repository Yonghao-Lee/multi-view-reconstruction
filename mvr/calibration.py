"""Camera calibration and lens-distortion correction.

A planar chessboard of known geometry is photographed, its inner corners are
detected and sub-pixel refined, and the correspondence between the known 3D
board coordinates and the measured 2D image coordinates is fed to a calibrator
to recover the intrinsic matrix K and the radial/tangential distortion
coefficients. `undistort_image` then inverts the distortion model by hand.
"""

from pathlib import Path
from typing import Tuple, Union

import cv2
import numpy as np
import scipy.ndimage
from PIL import Image


def get_3D_object_points(chessboard_size: tuple) -> np.ndarray:
    """Return the 3D coordinates of the chessboard's inner corners.

    The board lies on the plane Z = 0 with one corner at the origin and a unit
    spacing between corners, so corner (i, j) sits at (j, i, 0).

    Args:
        chessboard_size: (columns, rows) of inner corners.
    Returns:
        (rows*cols, 3) float32 array of object points.
    """
    cols, rows = chessboard_size
    grid_y, grid_x = np.mgrid[0:rows, 0:cols]

    x_flat = grid_x.flatten()              # all x coords
    y_flat = grid_y.flatten()              # all y coords
    z_flat = np.zeros_like(x_flat)         # the board is planar -> z = 0

    object_points = np.stack([x_flat, y_flat, z_flat], axis=1)
    return object_points.astype(np.float32)


def undistort_image(image: np.ndarray,
                    camera_matrix: np.ndarray,
                    dist_coeffs: np.ndarray) -> np.ndarray:
    """Undistort an image by inverse-mapping the Brown-Conrady model.

    For every *output* (undistorted) pixel we compute where it would have landed
    in the *distorted* image, then bilinearly sample there. Working backwards
    like this guarantees there are no holes in the result.

    Args:
        image: HxWxC image.
        camera_matrix: 3x3 intrinsic matrix.
        dist_coeffs: distortion coefficients [k1, k2, p1, p2, k3].
    Returns:
        The undistorted image, same shape as the input.
    """
    H, W = image.shape[:2]

    # Grid of undistorted pixel coordinates (u, v).
    grid_u, grid_v = np.meshgrid(np.arange(W), np.arange(H))

    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]
    cx = camera_matrix[0, 2]
    cy = camera_matrix[1, 2]

    # Pixel -> normalized camera coordinates.
    x = (grid_u - cx) / fx
    y = (grid_v - cy) / fy
    r2 = x ** 2 + y ** 2

    k1, k2, p1, p2, k3 = dist_coeffs.flatten()[:5]

    # Apply the radial + tangential distortion model.
    radial = 1 + k1 * r2 + k2 * (r2 ** 2) + k3 * (r2 ** 3)
    x_dist = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x ** 2)
    y_dist = y * radial + 2 * p2 * x * y + p1 * (r2 + 2 * y ** 2)

    # Back to pixel coordinates -> these are the sample locations.
    u_dist = x_dist * fx + cx
    v_dist = y_dist * fy + cy

    coords = np.stack((v_dist, u_dist), axis=0)
    undistorted = np.zeros_like(image)

    for c in range(image.shape[2]):
        undistorted[..., c] = scipy.ndimage.map_coordinates(
            image[..., c], coords, order=1, mode='constant', cval=0
        )

    return undistorted


def load_grayscale_image(image: np.ndarray) -> np.ndarray:
    """Convert an RGB image to single-channel grayscale by channel averaging."""
    return np.mean(image, axis=2).astype(np.uint8)


def calibrate_camera(object_points: np.ndarray,
                     corners: np.ndarray,
                     image_size: tuple) -> tuple:
    """Recover the intrinsic matrix and distortion coefficients from one view."""
    _, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
        [object_points], [corners], image_size, None, None
    )
    return camera_matrix, dist_coeffs


def find_chessboard_corners(image: np.ndarray, chessboard_size: tuple) -> np.ndarray:
    """Detect the inner chessboard corners; raise if the board is not found."""
    ret, corners = cv2.findChessboardCorners(image, chessboard_size, None)
    if ret is False:
        raise ValueError("Verify correct dimensions of chessboard")
    return corners


def refine_corners(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Refine detected corners to sub-pixel accuracy."""
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    return cv2.cornerSubPix(image, corners, (11, 11), (-1, -1), criteria)


def calibrate_camera_from_chessboard(image: Union[np.ndarray, str, Path],
                                     chessboard_size: Tuple[int, int]
                                     ) -> Tuple[np.ndarray, np.ndarray]:
    """End-to-end calibration from a single chessboard image (array or path)."""
    if not isinstance(image, np.ndarray):
        image = np.array(Image.open(image).convert("RGB"))
    grayscale_image = load_grayscale_image(image)
    corners = find_chessboard_corners(grayscale_image, chessboard_size)
    corners = refine_corners(grayscale_image, corners)
    object_points = get_3D_object_points(chessboard_size)
    camera_matrix, dist_coeffs = calibrate_camera(
        object_points, corners, grayscale_image.shape[::-1]
    )
    return camera_matrix, dist_coeffs


def draw_corners(image: np.ndarray, chessboard_size: tuple, corners: np.ndarray):
    """Overlay detected chessboard corners on an image (for debugging)."""
    import matplotlib.pyplot as plt
    cv2.drawChessboardCorners(image, chessboard_size, corners, True)
    plt.imshow(image)
    plt.title("Chessboard Corners")
    plt.show()
