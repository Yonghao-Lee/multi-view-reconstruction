"""Stereo rectification and SIFT feature matching.

`compute_matching_homographies` follows Hartley's algorithm: it sends the
epipole of the second image to infinity along the horizontal axis (so its
epipolar lines become horizontal) and then finds a matching homography for the
first image that minimizes the disparity between corresponding points. After
warping, matching points share a scanline, which is what stereo matching needs.
"""

import cv2
import numpy as np
import scipy.ndimage as ndimage


def compute_epipole(points1: np.ndarray, points2: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Compute the epipole as the right null space of F.

    The epipole e satisfies F e = 0, so it is the singular vector of F with the
    smallest singular value, dehomogenized to [x, y, 1].
    """
    _, _, V_t = np.linalg.svd(F)
    e = V_t[-1, :]
    return e / e[-1]


def compute_matching_homographies(e2: np.ndarray, F: np.ndarray, im2: np.ndarray,
                                  points1: np.ndarray, points2: np.ndarray) -> tuple:
    """Find rectifying homographies H1, H2 for an image pair (Hartley's method).

    Args:
        e2: epipole in the second image.
        F: fundamental matrix.
        im2: the second image (used only for its dimensions).
        points1, points2: matching points used to fit H1.
    Returns:
        (H1, H2) homographies that rectify image 1 and image 2 respectively.
    """
    h, w = im2.shape[:2]

    # Work in a frame centered on the image so the rotation is about the center.
    T = np.array([[1, 0, -w / 2.0],
                  [0, 1, -h / 2.0],
                  [0, 0, 1.0]])
    T_inv = np.array([[1, 0, w / 2.0],
                      [0, 1, h / 2.0],
                      [0, 0, 1.0]])

    e2_t = T @ e2  # epipole in the centered frame

    # Rotate the epipole onto the +x axis.
    mag = np.sqrt(e2_t[0] ** 2 + e2_t[1] ** 2)
    cos_a = e2_t[0] / mag
    sin_a = e2_t[1] / mag
    R = np.array([[cos_a, sin_a, 0],
                  [-sin_a, cos_a, 0],
                  [0, 0, 1]])

    e2_r = R @ e2_t           # now of the form (f, 0, 1)
    f = e2_r[0]

    # G sends the rotated epipole to infinity (third coordinate -> 0), so the
    # epipolar lines of image 2 become horizontal.
    G = np.array([[1, 0, 0],
                  [0, 1, 0],
                  [-1.0 / f, 0, 1]])

    H2 = T_inv @ G @ R @ T

    # Build a compatible H1 that maps image-1 points onto image-2 epipolar lines.
    e2_skew = np.array([[0, -e2[2], e2[1]],
                        [e2[2], 0, -e2[0]],
                        [-e2[1], e2[0], 0]])
    v = np.array([1.0, 1.0, 1.0])           # arbitrary member of the H family
    M = e2_skew @ F + np.outer(e2, v)
    H0 = H2 @ M

    pts1_h = np.column_stack([points1[:, :2], np.ones(points1.shape[0])])
    pts2_h = np.column_stack([points2[:, :2], np.ones(points2.shape[0])])

    p1_hat = (H0 @ pts1_h.T).T
    p2_hat = (H2 @ pts2_h.T).T
    p1_hat = p1_hat / p1_hat[:, 2:]
    p2_hat = p2_hat / p2_hat[:, 2:]

    # Least-squares affine correction that horizontally aligns the warped points.
    W_mat = np.column_stack([p1_hat[:, 0], p1_hat[:, 1], np.ones(p1_hat.shape[0])])
    x_target = p2_hat[:, 0]
    abc, _, _, _ = np.linalg.lstsq(W_mat, x_target, rcond=None)

    HA = np.array([[abc[0], abc[1], abc[2]],
                   [0, 1, 0],
                   [0, 0, 1]])
    H1 = HA @ H0

    return H1, H2


def compute_rectified_image(im: np.ndarray, H: np.ndarray) -> tuple:
    """Warp an image by a homography, expanding the canvas to fit the result.

    Returns the warped image and the (min_x, min_y) offset of the new canvas so
    point coordinates can be shifted consistently.
    """
    h, w = im.shape[:2]

    corners = np.array([[0, 0, 1],
                        [w - 1, 0, 1],
                        [w - 1, h - 1, 1],
                        [0, h - 1, 1]]).T
    warped_corners = H @ corners
    warped_corners = warped_corners / warped_corners[2:3, :]

    xs = warped_corners[0, :]
    ys = warped_corners[1, :]
    min_x, max_x = int(np.floor(xs.min())), int(np.ceil(xs.max()))
    min_y, max_y = int(np.floor(ys.min())), int(np.ceil(ys.max()))

    new_w = max_x - min_x
    new_h = max_y - min_y

    # Translate so the warped image starts at (0, 0) on the new canvas.
    T_offset = np.array([[1, 0, -min_x],
                         [0, 1, -min_y],
                         [0, 0, 1]], dtype=np.float64)
    H_total = T_offset @ H

    # Inverse map every output pixel back into the source and bilinearly sample.
    x_grid, y_grid = np.meshgrid(np.arange(new_w), np.arange(new_h))
    target_coords = np.vstack([x_grid.flatten(), y_grid.flatten(),
                               np.ones_like(x_grid.flatten())])
    source_coords = np.linalg.inv(H_total) @ target_coords
    source_coords = source_coords / source_coords[2, :]
    src_x = source_coords[0, :]
    src_y = source_coords[1, :]

    if im.ndim == 3:
        channels = im.shape[2]
        sampled = [ndimage.map_coordinates(im[:, :, c], [src_y, src_x], order=1, cval=0)
                   for c in range(channels)]
        new_image = np.stack(sampled, axis=-1).reshape((new_h, new_w, channels))
    else:
        new_image = ndimage.map_coordinates(im, [src_y, src_x], order=1, cval=0)
        new_image = new_image.reshape((new_h, new_w))

    return new_image.astype(np.uint8), (min_x, min_y)


def find_matches(img1: np.ndarray, img2: np.ndarray) -> tuple:
    """Detect and match SIFT keypoints between two images (Lowe ratio test).

    Returns:
        (kp1, kp2, good_matches) keypoints for each image and the filtered DMatches.
    """
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)

    index_params = dict(algorithm=1, trees=5)  # FLANN_INDEX_KDTREE
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(des1, des2, k=2)

    # Lowe's ratio test keeps only confident, distinctive matches.
    good_matches = [m for m, n in matches if m.distance < 0.75 * n.distance]
    return kp1, kp2, good_matches


def show_matches(img1, img2, kp1, kp2, matches):
    """Render and display the SIFT matches between two images."""
    import matplotlib.pyplot as plt
    result_img = cv2.drawMatches(
        img1, kp1, img2, kp2, matches, None,
        matchColor=(0, 255, 0), singlePointColor=(255, 0, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    plt.imshow(result_img)
    plt.title("SIFT Matches")
    plt.show()
    return result_img
