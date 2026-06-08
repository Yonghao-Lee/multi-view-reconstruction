"""Self-contained demo: reconstruct a 3D shape from two synthetic views.

No external data needed. We build a known 3D "house" point cloud, place two
calibrated cameras, project the points into both views (with a little pixel
noise), and then hand the 2D correspondences to the reconstruction pipeline in
`mvr` exactly as it would be used on real images:

    eight-point F  ->  essential matrix  ->  pose recovery  ->  triangulation

Because we know the ground-truth geometry, we can align the recovered cloud to
it (a similarity fit, since two-view SfM is only defined up to scale) and report
the reconstruction error. The script writes two artifacts to ../assets:

    spin.gif     - the recovered point cloud orbiting
    montage.png  - epipolar geometry in both views + GT-vs-recovered overlay
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from mvr.eight_point import compute_epipolar_lines, draw_lines, draw_points
from mvr.sfm import two_view_reconstruct

ASSETS = REPO_ROOT / "assets"
ASSETS.mkdir(exist_ok=True)
RNG = np.random.default_rng(0)


# --------------------------------------------------------------------------- #
# 1. A known 3D shape: a unit cube with a pitched roof ("house").
# --------------------------------------------------------------------------- #
def make_house(points_per_edge: int = 45) -> np.ndarray:
    """Densely sample the edges of a house-shaped wireframe."""
    c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)],
                 dtype=float)
    # Cube edges: pairs of corners differing in exactly one coordinate.
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8)
             if np.sum(np.abs(c[i] - c[j])) == 2]
    apex = np.array([0.0, 2.0, 0.0])
    top = [k for k in range(8) if c[k][1] == 1]          # the four top corners

    segments = [(c[i], c[j]) for i, j in edges]
    segments += [(c[k], apex) for k in top]              # roof ridges

    pts = []
    for a, b in segments:
        t = np.linspace(0, 1, points_per_edge)[:, None]
        pts.append(a * (1 - t) + b * t)
    pts = np.vstack(pts)

    # Place the house in front of camera 1 (positive depth).
    pts[:, 2] += 6.0
    return pts


# --------------------------------------------------------------------------- #
# 2. Two calibrated cameras and the synthetic correspondences.
# --------------------------------------------------------------------------- #
def rot_y(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), 0, np.sin(a)],
                     [0, 1, 0],
                     [-np.sin(a), 0, np.cos(a)]])


def project(K, R, t, X):
    """Project world points X (N,3) into pixels for camera (R, t)."""
    Xc = (R @ X.T + t).T
    x = (K @ Xc.T).T
    return x[:, :2] / x[:, 2:3]


def umeyama(src: np.ndarray, dst: np.ndarray):
    """Least-squares similarity (scale, R, t) mapping src onto dst."""
    n = src.shape[0]
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    cov = dc.T @ sc / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / (sc ** 2).sum() * n
    t = mu_d - s * R @ mu_s
    return s, R, t


def main():
    H = W = 512
    f, cx, cy = 800.0, W / 2, H / 2
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])

    X = make_house()

    # Camera 1 is the world origin; camera 2 is rotated and shifted sideways.
    R1, t1 = np.eye(3), np.zeros((3, 1))
    R2 = rot_y(12.0)
    C2 = np.array([[1.6], [0.3], [0.0]])          # camera-2 center in the world
    t2 = -R2 @ C2

    pts1 = project(K, R1, t1, X)
    pts2 = project(K, R2, t2, X)

    # A touch of detector noise so it is not a perfectly clean problem.
    pts1 += RNG.normal(0, 0.3, pts1.shape)
    pts2 += RNG.normal(0, 0.3, pts2.shape)

    # ---- the pipeline under test --------------------------------------------
    R_est, t_est, cloud = two_view_reconstruct(pts1, pts2, K)

    # Align recovered cloud to ground truth (SfM is up to a global similarity).
    s, R_al, t_al = umeyama(cloud, X)
    cloud_aligned = (s * (R_al @ cloud.T)).T + t_al
    rmse = np.sqrt(((cloud_aligned - X) ** 2).sum(1).mean())
    extent = np.linalg.norm(X.max(0) - X.min(0))
    print(f"reconstructed {len(cloud)} points | "
          f"RMSE {rmse:.4f} ({100 * rmse / extent:.2f}% of scene extent)")
    print(f"rotation error: {np.rad2deg(np.arccos((np.trace(R_est @ R2.T) - 1) / 2)):.3f} deg")

    render_montage(W, H, pts1, pts2, X, cloud_aligned, rmse, extent)
    render_spin(cloud_aligned)


# --------------------------------------------------------------------------- #
# 3a. Static montage for the README.
# --------------------------------------------------------------------------- #
def render_montage(W, H, pts1, pts2, X, cloud_aligned, rmse, extent):
    from mvr.eight_point import normalized_eight_point_alg
    F = normalized_eight_point_alg(pts1, pts2)

    idx = np.linspace(0, len(pts1) - 1, 16).astype(int)   # a few lines, uncluttered
    canvas1 = np.full((H, W, 3), 255, np.uint8)
    canvas2 = np.full((H, W, 3), 255, np.uint8)
    canvas1 = draw_lines(canvas1, compute_epipolar_lines(pts2[idx], F.T), (220, 60, 60), 1)
    canvas2 = draw_lines(canvas2, compute_epipolar_lines(pts1[idx], F), (220, 60, 60), 1)
    canvas1 = draw_points(canvas1, pts1, (40, 140, 40), 3)
    canvas2 = draw_points(canvas2, pts2, (40, 140, 40), 3)

    fig = plt.figure(figsize=(12, 4))
    ax1 = fig.add_subplot(1, 3, 1); ax1.imshow(canvas1); ax1.set_title("View 1 + epipolar lines"); ax1.axis("off")
    ax2 = fig.add_subplot(1, 3, 2); ax2.imshow(canvas2); ax2.set_title("View 2 + epipolar lines"); ax2.axis("off")
    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    ax3.scatter(*X.T, c="0.7", s=4, label="ground truth")
    ax3.scatter(*cloud_aligned.T, c=cloud_aligned[:, 1], cmap="viridis", s=4, label="recovered")
    ax3.set_title(f"Reconstruction\nRMSE {100 * rmse / extent:.2f}% of extent")
    ax3.legend(loc="upper right", fontsize=8); ax3.set_axis_off()
    ax3.view_init(elev=18, azim=-60)
    fig.tight_layout()
    fig.savefig(ASSETS / "montage.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {ASSETS / 'montage.png'}")


# --------------------------------------------------------------------------- #
# 3b. Orbiting GIF of the recovered cloud.
# --------------------------------------------------------------------------- #
def render_spin(cloud):
    center = cloud.mean(0)
    r = np.abs(cloud - center).max() * 1.1
    lim = [(center[i] - r, center[i] + r) for i in range(3)]

    frames = []
    for azim in range(0, 360, 10):
        fig = plt.figure(figsize=(4, 4), dpi=100)
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(*cloud.T, c=cloud[:, 1], cmap="viridis", s=6, depthshade=True)
        ax.set_xlim(lim[0]); ax.set_ylim(lim[1]); ax.set_zlim(lim[2])
        ax.set_box_aspect((1, 1, 1)); ax.set_axis_off()
        ax.view_init(elev=16, azim=azim)
        fig.subplots_adjust(0, 0, 1, 1)
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)

    imageio.mimsave(ASSETS / "spin.gif", frames, duration=0.08, loop=0)
    print(f"wrote {ASSETS / 'spin.gif'} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
