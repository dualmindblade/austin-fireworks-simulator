#!/usr/bin/env python3
"""
Fireworks line-of-sight analysis from lidar point clouds.

Builds a DSM (max-z surface: terrain + buildings + tree canopy) from LAZ tiles,
then for a grid of candidate observer locations computes the minimum fireworks
burst height that is visible over the intervening surface.

Usage:
    pip install "laspy[lazrs]" numpy matplotlib pyproj
    python fireworks_viewshed.py tiles/*.laz

Tiles: download from TxGIO DataHub (data.geographic.texas.gov, category=Lidar,
draw-search a box from Barton Springs Pool east to Auditorium Shores).

Outputs:
    viewshed.png      - heatmap of min visible burst height over the observer area
    viewshed.npz      - arrays + georeferencing if you want to post-process
"""

import sys
import glob
import numpy as np
import laspy
from pyproj import Transformer, CRS

# ----------------------------------------------------------------------------
# Config (WGS84 lat/lon; edit as needed)
# ----------------------------------------------------------------------------

# NOTE: all linear units are US survey FEET -- the LAZ CRS is NAD83(2011)
# Texas Central (ftUS) + NAVD88 (ftUS). Earlier comments said meters; wrong.

# Approximate fireworks barge position on Lady Bird Lake off Vic Mathias
# (Auditorium) Shores. Nudge this if you know where the barge actually sits.
BURST_LAT, BURST_LON = 30.263844, -97.749841

# Burst heights above the water surface to test (ft).
# ~200 ft = small shells, ~400-500 ft = typical show body, 800 ft = monster.
BURST_HEIGHTS = [180, 270, 360, 450, 540, 650, 800]

# Observer area of interest as (lat, lon) corners, or None to use the full
# extent of the LAZ data. The close-in Barton Springs run used:
#   OBS_SW = (30.2612, -97.7745); OBS_NE = (30.2668, -97.7660)
#   with OBS_GRID = 3.0, DSM_RES = 1.0, RAY_STEP = 2.0
OBS_SW = None
OBS_NE = None

OBS_GRID = 25.0         # observer grid spacing (ft)
EYE_HEIGHT = 5.6        # observer eye height above the DSM surface (ft)
DSM_RES = 3.0           # DSM cell size (ft)
RAY_STEP = 6.0          # sampling step along sightlines (ft)
CANOPY_MARGIN = 3.0     # extra clearance (ft) required over the surface;
                        # bump this up to be pessimistic about summer leaf-on
                        # growth vs. the (leaf-off-ish) March flight date.

# ----------------------------------------------------------------------------


def build_dsm(paths):
    """Grid max-z per cell across all LAZ files.

    Returns dsm, xmin, ymin, xmax, ymax, crs."""
    # First pass: bounds + CRS from headers
    xmin = ymin = np.inf
    xmax = ymax = -np.inf
    crs = None
    for p in paths:
        with laspy.open(p) as f:
            h = f.header
            xmin, ymin = min(xmin, h.mins[0]), min(ymin, h.mins[1])
            xmax, ymax = max(xmax, h.maxs[0]), max(ymax, h.maxs[1])
            if crs is None:
                crs = h.parse_crs()
    if crs is None:
        sys.exit("No CRS found in LAZ headers; specify one manually.")
    print(f"CRS: {crs.name}")
    print(f"Bounds: ({xmin:.0f},{ymin:.0f}) - ({xmax:.0f},{ymax:.0f})")

    ncols = int(np.ceil((xmax - xmin) / DSM_RES)) + 1
    nrows = int(np.ceil((ymax - ymin) / DSM_RES)) + 1
    print(f"DSM grid: {ncols} x {nrows} @ {DSM_RES} m")
    dsm = np.full((nrows, ncols), -np.inf, dtype=np.float32)

    for p in paths:
        print(f"  reading {p}")
        with laspy.open(p) as f:
            for pts in f.chunk_iterator(5_000_000):
                # Drop classified noise (7 = low noise, 18 = high noise)
                cls = np.asarray(pts.classification)
                keep = (cls != 7) & (cls != 18)
                x = np.asarray(pts.x)[keep]
                y = np.asarray(pts.y)[keep]
                z = np.asarray(pts.z)[keep].astype(np.float32)
                ci = ((x - xmin) / DSM_RES).astype(np.int64)
                ri = ((y - ymin) / DSM_RES).astype(np.int64)
                np.maximum.at(dsm, (ri, ci), z)

    # Fill empty cells (water voids, occlusions) by nearest valid value so
    # sightlines over the lake/pool don't hit -inf. Water is flat and low,
    # so nearest-fill is safe for this purpose.
    empty = ~np.isfinite(dsm)
    if empty.any():
        from scipy.ndimage import distance_transform_edt
        idx = distance_transform_edt(empty, return_distances=False,
                                     return_indices=True)
        dsm = dsm[tuple(idx)]
    return dsm, xmin, ymin, xmax, ymax, crs


def sample_dsm(dsm, x0, y0, xs, ys):
    """Bilinear-ish (nearest) sample of the DSM at projected coords."""
    ci = np.clip(((xs - x0) / DSM_RES).astype(np.int64), 0, dsm.shape[1] - 1)
    ri = np.clip(((ys - y0) / DSM_RES).astype(np.int64), 0, dsm.shape[0] - 1)
    return dsm[ri, ci]


def main():
    paths = []
    for a in sys.argv[1:]:
        paths.extend(glob.glob(a))
    if not paths:
        sys.exit(__doc__)

    dsm, x0, y0, x1, y1, crs = build_dsm(paths)

    # Optional nice-to-have: scipy is only needed for void filling
    to_proj = Transformer.from_crs(CRS.from_epsg(4326), crs, always_xy=True)

    bx, by = to_proj.transform(BURST_LON, BURST_LAT)
    ground_at_burst = sample_dsm(dsm, x0, y0, np.array([bx]), np.array([by]))[0]
    print(f"Surface elevation at barge location: {ground_at_burst:.1f} m")

    # Observer grid
    if OBS_SW is None:
        sw = (x0 + DSM_RES, y0 + DSM_RES)
        ne = (x1 - DSM_RES, y1 - DSM_RES)
    else:
        sw = to_proj.transform(OBS_SW[1], OBS_SW[0])
        ne = to_proj.transform(OBS_NE[1], OBS_NE[0])
    ox = np.arange(sw[0], ne[0], OBS_GRID)
    oy = np.arange(sw[1], ne[1], OBS_GRID)
    OX, OY = np.meshgrid(ox, oy)
    obs_surface = sample_dsm(dsm, x0, y0, OX.ravel(), OY.ravel())
    obs_z = obs_surface + EYE_HEIGHT
    n_obs = OX.size
    print(f"Observer grid: {len(ox)} x {len(oy)} = {n_obs} points")

    # NOTE: obs_z sits EYE_HEIGHT above the DSM, i.e. above canopy if the
    # observer cell itself is under a tree. That flags "the sky is visible
    # from this column" rather than "you can see from under this tree".
    # Interpreting the map: open cells (lawn, pool deck, water) are the
    # trustworthy ones; cells inside dense canopy are optimistic.

    min_visible = np.full(n_obs, np.nan, dtype=np.float32)

    dx = bx - OX.ravel()
    dy = by - OY.ravel()
    dist = np.hypot(dx, dy)
    n_steps = int(dist.max() / RAY_STEP)
    # Fractions along ray, excluding endpoints; skip the first ~15 m so the
    # observer's own tree/cell doesn't self-occlude.
    t = np.linspace(0.0, 1.0, n_steps)[1:-1]

    for h in sorted(BURST_HEIGHTS):
        burst_z = ground_at_burst + h
        vis = np.ones(n_obs, dtype=bool)
        # Vectorize over observers, loop over ray steps (memory-friendly)
        for i, f in enumerate(t):
            if i and i % 1500 == 0:
                print(f"    step {i}/{len(t)}, {int(vis.sum())} candidates")
            d = dist * f
            active = vis & (d > 15.0) & (d < dist - 10.0)
            if not active.any():
                continue
            sx = OX.ravel()[active] + dx[active] * f
            sy = OY.ravel()[active] + dy[active] * f
            surf = sample_dsm(dsm, x0, y0, sx, sy)
            los_z = obs_z[active] + (burst_z - obs_z[active]) * f
            blocked = surf + CANOPY_MARGIN > los_z
            idx = np.flatnonzero(active)[blocked]
            vis[idx] = False
        newly = vis & np.isnan(min_visible)
        min_visible[newly] = h
        print(f"burst {h:>4} m: {vis.mean()*100:5.1f}% of grid can see it")

    result = min_visible.reshape(OX.shape)

    # Plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors

    aspect = (ne[1] - sw[1]) / (ne[0] - sw[0])
    fig, ax = plt.subplots(figsize=(11, max(6.0, min(13.0, 9.0 * aspect + 1.5))))
    # Hillshade-ish background from the DSM over the observer area,
    # downsampled so a full-extent run doesn't feed imshow 200M cells.
    r0 = int((sw[1] - y0) / DSM_RES); r1 = int((ne[1] - y0) / DSM_RES)
    c0 = int((sw[0] - x0) / DSM_RES); c1 = int((ne[0] - x0) / DSM_RES)
    step = max(1, (c1 - c0) // 2600)
    bg = dsm[r0:r1:step, c0:c1:step]
    ax.imshow(bg, cmap="gray", origin="lower",
              extent=[sw[0], ne[0], sw[1], ne[1]], alpha=0.8)

    cmap = plt.get_cmap("RdYlGn_r", len(BURST_HEIGHTS))
    norm = colors.BoundaryNorm(sorted(BURST_HEIGHTS) + [max(BURST_HEIGHTS)+50],
                               cmap.N)
    m = ax.imshow(result, cmap=cmap, norm=norm, origin="lower",
                  extent=[sw[0], ne[0], sw[1], ne[1]], alpha=0.55)
    ax.plot(bx, by, marker="*", ms=15, mec="k", mfc="gold", ls="none")
    ax.annotate("barge", (bx, by), textcoords="offset points", xytext=(8, 6),
                color="w", fontsize=9)
    px, py = to_proj.transform(-97.77110, 30.26400)  # Barton Springs Pool
    ax.plot(px, py, marker="o", ms=7, mec="k", mfc="deepskyblue", ls="none")
    ax.annotate("Barton Springs", (px, py), textcoords="offset points",
                xytext=(8, 6), color="w", fontsize=9)
    fig.colorbar(m, ax=ax, label="Minimum visible burst height (ft)")
    ax.set_title("Fireworks visibility, full lidar extent\n"
                 "(gray = no sightline at any tested height)")
    ax.set_xlabel("Easting (ftUS)"); ax.set_ylabel("Northing (ftUS)")
    fig.tight_layout()
    fig.savefig("viewshed_full.png", dpi=200)
    np.savez_compressed("viewshed_full.npz", min_visible=result, ox=ox, oy=oy,
                        crs=crs.to_wkt(), burst_xy=(bx, by))
    print("Wrote viewshed_full.png and viewshed_full.npz")


if __name__ == "__main__":
    main()
