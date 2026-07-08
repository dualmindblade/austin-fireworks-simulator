#!/usr/bin/env python3
"""
Export a walkable-corridor point cloud + ground grid for the three.js
fireworks stroll in fireworks_walk/.

Reads the same TxGIO stratmap21-28cm LAZ tiles as fireworks_viewshed.py
(NAD83(2011) Texas Central ftUS + NAVD88 ftUS -- ALL UNITS ARE FEET),
crops to a corridor box, voxel-subsamples per class group, and writes:

    fireworks_walk/data/points.bin     pos f32*3 | col u8*3 | size u8 | ground f32
    fireworks_walk/data/manifest.json  layout + georeferencing + burst/spawn

Local frame: e = SPx - x0 (ft east), n = SPy - y0 (ft north), u = z - z0 (ft up).
Positions in the bin are already swizzled for three.js (Y-up): [e, u, -n].

Usage:
    python export_walk.py "E:\\misc\\tiles\\*.laz"
    python export_walk.py "E:\\misc\\tiles\\*.laz" --cap 8000000 ^
        --box 30.2590 -97.7560 30.2700 -97.7420 --out fireworks_walk/data
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import laspy
from pyproj import Transformer, CRS

# Keep in sync with fireworks_viewshed.py
BURST_LAT, BURST_LON = 30.263844, -97.749841
# Lawn just SE of Barton Springs Pool -- where the stroll starts
SPAWN_LAT, SPAWN_LON = 30.26370, -97.77020

# Corridor: Barton Springs Pool <-> Zilker <-> Auditorium Shores + skyline
BOX_SW = (30.2560, -97.7800)
BOX_NE = (30.2720, -97.7380)

DENSE_VOX = 2.0      # ft voxel: veg, buildings, unclassified, bridges
COARSE_VOX = 5.0     # ft voxel: ground, water
GROUND_RES = 5.0     # ft: walking-height grid (class 2/20 only)
DROP_CLS = (7, 18)   # noise
COARSE_CLS = (2, 9, 20)

# rendered point diameter per class, ft (uint8-encoded in 0.05 ft units)
# ground is oversized: it sits on a 5 ft voxel grid and must read as a
# continuous surface at grazing angles
SIZE_FT = {0: 1.8, 1: 1.8, 2: 4.2, 3: 2.2, 4: 2.4, 5: 2.4,
           6: 2.6, 9: 4.5, 17: 2.4, 20: 4.2}

# dusk base colors per class (pre-shading)
BASE_RGB = {0: (84, 82, 78), 1: (84, 82, 78),
            2: (96, 88, 74), 20: (96, 88, 74),
            3: (74, 88, 52), 4: (60, 94, 56), 5: (58, 94, 56),
            6: (106, 100, 108), 17: (98, 95, 99), 9: (30, 40, 62)}


def voxel_key(e, n, z, vox, e0, n0):
    kx = ((e - e0) / vox).astype(np.int64)
    ky = ((n - n0) / vox).astype(np.int64)
    kz = (z / vox).astype(np.int64) + 512          # z is NAVD88 ft, > -2000
    nx = np.int64(120_000 / vox)                    # > any corridor extent
    ny = nx
    return (kz * ny + ky) * nx + kx


class GroupAcc:
    """Per-voxel-size accumulator with per-tile dedup."""

    def __init__(self, vox, e0, n0):
        self.vox, self.e0, self.n0 = vox, e0, n0
        self.tile_parts = []      # consolidated per tile
        self.parts = []           # current tile chunks

    def add(self, e, n, z, inten, cls):
        key = voxel_key(e, n, z, self.vox, self.e0, self.n0)
        self.parts.append((key, e.astype(np.float32), n.astype(np.float32),
                           z.astype(np.float32), inten.astype(np.uint16),
                           cls.astype(np.uint8)))

    def _consolidate(self, parts):
        key = np.concatenate([p[0] for p in parts])
        _, first = np.unique(key, return_index=True)
        out = tuple(np.concatenate([p[i] for p in parts])[first]
                    for i in range(1, 6))
        return (key[first],) + out

    def end_tile(self):
        if self.parts:
            self.tile_parts.append(self._consolidate(self.parts))
            self.parts = []

    def finish(self):
        """Global dedup across tiles. Returns e, n, z, inten, cls."""
        if not self.tile_parts:
            z = np.zeros(0, np.float32)
            return z, z, z, np.zeros(0, np.uint16), np.zeros(0, np.uint8)
        merged = self._consolidate(self.tile_parts)
        self.tile_parts = []
        return merged[1:]


def fill_voids(grid):
    from scipy.ndimage import distance_transform_edt
    empty = ~np.isfinite(grid)
    if empty.any():
        idx = distance_transform_edt(empty, return_distances=False,
                                     return_indices=True)
        grid = grid[tuple(idx)]
    return grid


def colorize(cls, inten, hag, rng):
    i = np.clip(inten.astype(np.float32) / 4500.0, 0.0, 1.0) ** 0.6
    rgb = np.empty((len(cls), 3), np.float32)
    for c in np.unique(cls):
        m = cls == c
        b = np.asarray(BASE_RGB.get(int(c), BASE_RGB[1]), np.float32)
        lo = 0.45 if c == 6 else 0.5
        rgb[m] = b * (lo + (1.1 - lo) * i[m])[:, None]
    # canopy depth cue: tops brighter, interiors darker
    veg = (cls == 3) | (cls == 4) | (cls == 5)
    if veg.any():
        depth = np.clip(hag[veg] / 45.0, 0.0, 1.0)
        rgb[veg] *= (0.68 + 0.47 * depth)[:, None]
    # sprinkle lit windows on buildings for the dusk skyline
    bld = np.flatnonzero(cls == 6)
    if bld.size:
        lit = bld[(rng.random(bld.size) < 0.015) & (hag[bld] > 14)]
        rgb[lit] = np.array([255, 196, 110], np.float32) * \
            (0.7 + 0.4 * rng.random((lit.size, 1)))
    return np.clip(rgb, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patterns", nargs="+")
    ap.add_argument("--out", default=os.path.join("fireworks_walk", "data"))
    ap.add_argument("--cap", type=int, default=14_000_000)
    ap.add_argument("--box", nargs=4, type=float,
                    metavar=("SWLAT", "SWLON", "NELAT", "NELON"))
    args = ap.parse_args()

    paths = sorted({p for pat in args.patterns for p in glob.glob(pat)})
    if not paths:
        sys.exit("no LAZ files matched")

    sw = tuple(args.box[:2]) if args.box else BOX_SW
    ne = tuple(args.box[2:]) if args.box else BOX_NE

    with laspy.open(paths[0]) as f:
        crs = f.header.parse_crs()
    print(f"CRS: {crs.name}")
    to_proj = Transformer.from_crs(CRS.from_epsg(4326), crs, always_xy=True)

    # box corners in State Plane (project all 4; box is axis-aligned in latlon)
    cx = [sw[1], ne[1], sw[1], ne[1]]
    cy = [sw[0], sw[0], ne[0], ne[0]]
    bx4, by4 = to_proj.transform(cx, cy)
    exmin, exmax = min(bx4), max(bx4)
    eymin, eymax = min(by4), max(by4)
    x0 = round((exmin + exmax) / 2.0)
    y0 = round((eymin + eymax) / 2.0)
    print(f"corridor: {exmax-exmin:.0f} x {eymax-eymin:.0f} ft, "
          f"origin SP ({x0}, {y0})")

    e0, e1 = exmin - x0, exmax - x0     # local-frame box
    n0, n1 = eymin - y0, eymax - y0

    dense = GroupAcc(DENSE_VOX, e0, n0)
    coarse = GroupAcc(COARSE_VOX, e0, n0)
    drop = np.array(DROP_CLS)
    coarse_set = np.array(COARSE_CLS)

    n_stream = 0
    for p in paths:
        with laspy.open(p) as f:
            h = f.header
            if (h.maxs[0] < exmin or h.mins[0] > exmax or
                    h.maxs[1] < eymin or h.mins[1] > eymax):
                continue
            print(f"  reading {os.path.basename(p)}")
            for pts in f.chunk_iterator(5_000_000):
                x = np.asarray(pts.x)
                y = np.asarray(pts.y)
                cls = np.asarray(pts.classification)
                keep = ((x >= exmin) & (x <= exmax) &
                        (y >= eymin) & (y <= eymax) &
                        ~np.isin(cls, drop))
                if not keep.any():
                    continue
                e = (x[keep] - x0).astype(np.float32)
                n = (y[keep] - y0).astype(np.float32)
                z = np.asarray(pts.z)[keep].astype(np.float32)
                inten = np.asarray(pts.intensity)[keep]
                cls = cls[keep]
                n_stream += len(e)
                is_coarse = np.isin(cls, coarse_set)
                if is_coarse.any():
                    coarse.add(e[is_coarse], n[is_coarse], z[is_coarse],
                               inten[is_coarse], cls[is_coarse])
                fine = ~is_coarse
                if fine.any():
                    dense.add(e[fine], n[fine], z[fine],
                              inten[fine], cls[fine])
        dense.end_tile()
        coarse.end_tile()
    print(f"streamed {n_stream/1e6:.1f} M in-box points")

    de, dn, dz, di, dc = dense.finish()
    ce, cn, cz, ci, cc = coarse.finish()
    print(f"after voxel dedup: dense {len(de)/1e6:.2f} M, "
          f"coarse {len(ce)/1e6:.2f} M")

    # ---- ground walking grid from ground-classified coarse points ----------
    gm = (cc == 2) | (cc == 20)
    gcols = int(np.ceil((e1 - e0) / GROUND_RES)) + 1
    grows = int(np.ceil((n1 - n0) / GROUND_RES)) + 1
    ground = np.full((grows, gcols), np.inf, dtype=np.float32)
    gci = np.clip(((ce[gm] - e0) / GROUND_RES).astype(np.int64), 0, gcols - 1)
    gri = np.clip(((cn[gm] - n0) / GROUND_RES).astype(np.int64), 0, grows - 1)
    np.minimum.at(ground, (gri, gci), cz[gm])
    ground[~np.isfinite(ground)] = np.inf
    print(f"ground grid {gcols} x {grows}, "
          f"{np.isfinite(ground).mean()*100:.0f}% direct coverage")
    ground = fill_voids(ground)

    def ground_at(e, n):
        ci_ = np.clip(((e - e0) / GROUND_RES).astype(np.int64), 0, gcols - 1)
        ri_ = np.clip(((n - n0) / GROUND_RES).astype(np.int64), 0, grows - 1)
        return ground[ri_, ci_]

    # ---- cap dense only (ground/water coverage matters more per point) ------
    rng = np.random.default_rng(42)
    cap_dense = max(args.cap - len(ce), 1_000_000)
    if len(de) > cap_dense:
        print(f"capping dense {len(de)/1e6:.2f} M -> {cap_dense/1e6:.1f} M "
              f"(keeping all {len(ce)/1e6:.2f} M coarse)")
        keep = rng.permutation(len(de))[:cap_dense]
        de, dn, dz = de[keep], dn[keep], dz[keep]
        di, dc = di[keep], dc[keep]

    # ---- combine, color, global shuffle -------------------------------------
    e = np.concatenate([de, ce]); n = np.concatenate([dn, cn])
    z = np.concatenate([dz, cz]); inten = np.concatenate([di, ci])
    cls = np.concatenate([dc, cc])
    del de, dn, dz, di, dc, ce, cn, cz, ci, cc

    hag = z - ground_at(e, n)
    col = colorize(cls, inten, hag, rng)
    size = np.array([SIZE_FT.get(int(c), 1.8) for c in range(256)],
                    np.float32)[cls]
    size_u8 = np.clip(size / 0.05, 1, 255).astype(np.uint8)

    # global shuffle so drawRange decimation in the viewer stays uniform
    order = rng.permutation(len(e))
    e, n, z = e[order], n[order], z[order]
    col, size_u8, cls = col[order], size_u8[order], cls[order]

    # ---- reference elevations & georeferencing ------------------------------
    bxy = to_proj.transform(BURST_LON, BURST_LAT)
    be, bn = bxy[0] - x0, bxy[1] - y0
    sxy = to_proj.transform(SPAWN_LON, SPAWN_LAT)
    se, sn = sxy[0] - x0, sxy[1] - y0
    z0 = float(ground_at(np.array([be]), np.array([bn]))[0])  # ~ lake surface
    print(f"z0 (lake surface at barge): {z0:.1f} ft NAVD88")

    inv = Transformer.from_crs(crs, CRS.from_epsg(4326), always_xy=True)
    ee, nn = np.meshgrid(np.linspace(e0, e1, 7), np.linspace(n0, n1, 7))
    lon, lat = inv.transform(ee.ravel() + x0, nn.ravel() + y0)
    A = np.c_[np.ones(ee.size), ee.ravel(), nn.ravel()]
    ca, *_ = np.linalg.lstsq(A, lon, rcond=None)
    cb, *_ = np.linalg.lstsq(A, lat, rcond=None)
    aff_err = max(np.abs(A @ ca - lon).max(), np.abs(A @ cb - lat).max())

    # ---- write ---------------------------------------------------------------
    os.makedirs(args.out, exist_ok=True)
    pos = np.empty((len(e), 3), np.float32)
    pos[:, 0] = e
    pos[:, 1] = z - z0
    pos[:, 2] = -n
    ground_u = (ground - z0).astype(np.float32)

    blobs = [pos.tobytes(), col.tobytes(), size_u8.tobytes(),
             ground_u.tobytes()]
    names = ["pos", "col", "size", "ground"]
    offsets, off = {}, 0
    for nm, b in zip(names, blobs):
        offsets[nm] = [off, len(b)]
        off += len(b)
    bin_path = os.path.join(args.out, "points.bin")
    with open(bin_path, "wb") as f:
        for b in blobs:
            f.write(b)

    counts = {int(c): int(cnt) for c, cnt in
              zip(*np.unique(cls, return_counts=True))}
    manifest = {
        "version": 1,
        "crs": crs.name,
        "units": "ftUS",
        "origin_sp": [float(x0), float(y0), z0],
        "swizzle": "bin positions are [e, u, -n] (three.js Y-up)",
        "n_points": int(len(e)),
        "bytes": offsets,
        "ground_grid": {"e0": float(e0), "n0": float(n0),
                        "res": GROUND_RES, "ncols": gcols, "nrows": grows,
                        "layout": "row-major, row r at n = n0 + r*res"},
        "burst": {"e": float(be), "n": float(bn), "water_u": 0.0},
        "spawn": {"e": float(se), "n": float(sn)},
        "to_lonlat": {"lon": ca.tolist(), "lat": cb.tolist(),
                      "note": "lon = a0 + a1*e + a2*n (same for lat)",
                      "max_err_deg": float(aff_err)},
        "class_counts": counts,
        "eye_height_ft": 5.6,
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)

    print(f"wrote {bin_path} ({off/1e6:.0f} MB), {len(e)/1e6:.2f} M points")
    print(f"burst at local ({be:.0f}, {bn:.0f}), spawn ({se:.0f}, {sn:.0f}), "
          f"spawn->burst {np.hypot(be-se, bn-sn):.0f} ft")
    print(f"affine lat/lon max error: {aff_err:.2e} deg")


if __name__ == "__main__":
    main()
