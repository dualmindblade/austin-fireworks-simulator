#!/usr/bin/env python3
"""
"Photo mode" for the fireworks stroll: render one frame offline using EVERY
raw lidar point in the corridor (~241M, no voxel dedup, no cap), which the
live viewer can't afford. Same local frame, colors, sky and fog as the
viewer, so a pose exported with the P key reproduces exactly what you saw.

    python photo_full.py photo_pose.json
    python photo_full.py photo_pose.json --out night.png --burst 500
    python photo_full.py --at 30.26630 -97.75860 --look-burst --h 500

Pose JSON fields (written by the viewer's P key):
    e, n, u   camera position, local frame ft (u above lake surface)
    yaw, pitch, fov, burst
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import laspy
from pyproj import Transformer, CRS

from export_walk import colorize, DROP_CLS

FOG_D = 5e-5
ZEN = np.array([10, 14, 36], np.float32) / 255
HOR = np.array([59, 42, 60], np.float32) / 255
WEST = np.array([-0.875, 0.485])     # (e, n) WNW sunset remnant
GLOW = np.array([0.94, 0.34])        # (e, n) downtown glow
GOLD = [(1.0, 0.824, 0.478), (1.0, 0.702, 0.278)]


def basis(yaw, pitch):
    fwd = np.array([-np.sin(yaw) * np.cos(pitch),
                    np.cos(yaw) * np.cos(pitch),
                    np.sin(pitch)])                       # (e, n, u)
    right = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    up = np.cross(right, fwd)
    return fwd, right, up


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pose", nargs="?", help="photo_pose.json from the viewer")
    ap.add_argument("--at", nargs=2, type=float, metavar=("LAT", "LON"))
    ap.add_argument("--look-burst", action="store_true")
    ap.add_argument("--h", type=float, default=500, help="burst height ft")
    ap.add_argument("--burst", type=float, default=-1,
                    help="paint a burst at this height; 0 = none; -1 = pose value")
    ap.add_argument("--t", type=float, default=0.9, help="burst age, seconds")
    ap.add_argument("--out", default="photo.png")
    ap.add_argument("--width", type=int, default=3840)
    ap.add_argument("--height", type=int, default=2160)
    ap.add_argument("--ss", type=int, default=2, help="supersampling factor")
    ap.add_argument("--fov", type=float, default=70.0)
    ap.add_argument("--tiles", default=r"E:\misc\tiles\*.laz")
    ap.add_argument("--data", default=os.path.join("fireworks_walk", "data"))
    args = ap.parse_args()

    man = json.load(open(os.path.join(args.data, "manifest.json")))
    x0, y0, z0 = man["origin_sp"]
    G = man["ground_grid"]
    off, ln = man["bytes"]["ground"]
    with open(os.path.join(args.data, "points.bin"), "rb") as f:
        f.seek(off)
        ground_u = np.frombuffer(f.read(ln), np.float32).reshape(
            G["nrows"], G["ncols"]).copy()

    def ground_at(e, n):
        ci = np.clip(((e - G["e0"]) / G["res"]).astype(np.int64), 0, G["ncols"] - 1)
        ri = np.clip(((n - G["n0"]) / G["res"]).astype(np.int64), 0, G["nrows"] - 1)
        return ground_u[ri, ci]

    # ---- pose ----------------------------------------------------------------
    burst_h = args.h
    if args.pose:
        p = json.load(open(args.pose))
        pe, pn, pu = p["e"], p["n"], p["u"]
        yaw, pitch, fov = p["yaw"], p["pitch"], p.get("fov", args.fov)
        burst_h = p.get("burst", args.h)
    elif args.at:
        crs = None
        for pth in sorted(glob.glob(args.tiles)):
            with laspy.open(pth) as f:
                crs = f.header.parse_crs()
            break
        tr = Transformer.from_crs(CRS.from_epsg(4326), crs, always_xy=True)
        ex, ny = tr.transform(args.at[1], args.at[0])
        pe, pn = ex - x0, ny - y0
        pu = float(ground_at(np.array([pe]), np.array([pn]))[0]) + man["eye_height_ft"]
        yaw = pitch = 0.0
        fov = args.fov
    else:
        sys.exit("give a pose json or --at LAT LON")

    be, bn = man["burst"]["e"], man["burst"]["n"]
    if args.look_burst or args.at:
        dx, dz = be - pe, -(bn - pn)
        yaw = np.arctan2(-dx, -dz)
        pitch = np.arctan2(burst_h - pu, np.hypot(dx, dz))
    if args.burst >= 0:
        burst_h = args.burst
    paint_burst = args.burst != 0

    W, H = args.width * args.ss, args.height * args.ss
    f_px = (H / 2) / np.tan(np.radians(fov) / 2)
    fwd, right, up = basis(yaw, pitch)
    cam = np.array([pe, pn, pu])
    print(f"camera ({pe:.0f}, {pn:.0f}, {pu:.1f}) yaw {np.degrees(yaw):.1f} "
          f"pitch {np.degrees(pitch):.1f} | burst {burst_h:.0f} ft | "
          f"{W}x{H} (ss {args.ss})")

    # ---- z-buffer: int64 = depth(24b, 1/8 ft) << 24 | rgb(24b) ---------------
    # int64 keeps scipy.ndimage happy; packed values stay under 2^48
    EMPTY = np.int64(1) << np.int64(60)
    zbuf = np.full(W * H, EMPTY, np.int64)

    # analytic ground/lake plane at u = -0.6 so gaps at your feet aren't sky
    jj, ii = np.meshgrid(np.arange(W, dtype=np.float32),
                         np.arange(H, dtype=np.float32))
    a = (jj + 0.5 - W / 2) / f_px
    b = (H / 2 - ii - 0.5) / f_px
    del jj, ii
    dir_e = fwd[0] + a * right[0] + b * up[0]
    dir_n = fwd[1] + a * right[1] + b * up[1]
    dir_u = fwd[2] + a * right[2] + b * up[2]
    nrm = np.sqrt(1 + a * a + b * b)
    del a, b
    # ray param s along the UNnormalized D = fwd + a*right + b*up equals the
    # camera-space depth (dot(D, fwd) = 1), which keeps this block simple
    down = dir_u < -1e-4
    s = np.where(down, (pu + 0.6) / np.maximum(-dir_u, 1e-9), np.inf)
    hit = down & (s < 40000)
    he = pe + dir_e[hit] * s[hit]
    hn = pn + dir_n[hit] * s[hit]
    lake = ground_at(he, hn) < 3.5
    earth_rgb = (20 << 16) | (18 << 8) | 14
    lake_rgb = (24 << 16) | (34 << 8) | 58
    prgb = np.where(lake, np.int64(lake_rgb), np.int64(earth_rgb))
    dq = np.clip(s[hit] * 8, 0, (1 << 24) - 1).astype(np.int64) << np.int64(24)
    zbuf[np.flatnonzero(hit.ravel())] = dq | prgb
    del he, hn, lake, prgb, dq, s, hit, down

    # ---- stream every raw point ----------------------------------------------
    e0b, e1b = G["e0"], G["e0"] + G["ncols"] * G["res"]
    n0b, n1b = G["n0"], G["n0"] + G["nrows"] * G["res"]
    drop = np.array(DROP_CLS)
    rng = np.random.default_rng(7)
    n_pts = 0
    t0 = time.time()
    for pth in sorted(glob.glob(args.tiles)):
        with laspy.open(pth) as f:
            h = f.header
            if (h.maxs[0] < e0b + x0 or h.mins[0] > e1b + x0 or
                    h.maxs[1] < n0b + y0 or h.mins[1] > n1b + y0):
                continue
            print(f"  {os.path.basename(pth)}")
            for pts in f.chunk_iterator(5_000_000):
                cls = np.asarray(pts.classification)
                x = np.asarray(pts.x)
                y = np.asarray(pts.y)
                keep = (~np.isin(cls, drop) &
                        (x >= e0b + x0) & (x <= e1b + x0) &
                        (y >= n0b + y0) & (y <= n1b + y0))
                if not keep.any():
                    continue
                e = (x[keep] - x0 - pe).astype(np.float32)
                n = (y[keep] - y0 - pn).astype(np.float32)
                u = (np.asarray(pts.z)[keep] - z0 - pu).astype(np.float32)
                zc = e * fwd[0] + n * fwd[1] + u * fwd[2]
                front = zc > 1.0
                if not front.any():
                    continue
                e, n, u, zc = e[front], n[front], u[front], zc[front]
                xc = e * right[0] + n * right[1] + u * right[2]
                yc = e * up[0] + n * up[1] + u * up[2]
                px = (W / 2 + xc / zc * f_px).astype(np.int64)
                py = (H / 2 - yc / zc * f_px).astype(np.int64)
                ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
                if not ok.any():
                    continue
                sel = np.flatnonzero(keep)[front][ok]
                cls_s = cls[sel]
                inten = np.asarray(pts.intensity)[sel]
                eab = np.asarray(pts.x)[sel] - x0
                nab = np.asarray(pts.y)[sel] - y0
                zab = np.asarray(pts.z)[sel] - z0
                hag = zab - ground_at(eab, nab)
                col = colorize(cls_s, inten, hag, rng).astype(np.int64)
                rgb = (col[:, 0] << np.int64(16)) | (col[:, 1] << np.int64(8)) | col[:, 2]
                dq = np.clip(zc[ok] * 8, 0, (1 << 24) - 1).astype(np.int64) << np.int64(24)
                packed = dq | rgb
                pxo, pyo, zco = px[ok], py[ok], zc[ok]
                np.minimum.at(zbuf, pyo * W + pxo, packed)
                # distance-tiered splats: a 1 px dot under-covers near geometry
                for lim, offs in ((1400, ((0, 1), (1, 0), (1, 1))),
                                  (350, ((-1, -1), (-1, 0), (-1, 1),
                                         (0, -1), (1, -1)))):
                    m = zco < lim
                    if not m.any():
                        continue
                    pk = packed[m]
                    for dx_, dy_ in offs:
                        qx = np.clip(pxo[m] + dx_, 0, W - 1)
                        qy = np.clip(pyo[m] + dy_, 0, H - 1)
                        np.minimum.at(zbuf, qy * W + qx, pk)
                n_pts += int(ok.sum())
    print(f"projected {n_pts/1e6:.1f} M points in {time.time()-t0:.0f} s")

    # ---- fill pinholes: nearest-depth neighbor wins ---------------------------
    from scipy.ndimage import minimum_filter
    zb2 = zbuf.reshape(H, W)
    for _ in range(2):
        empty = zb2 == EMPTY
        if not empty.any():
            break
        filled = minimum_filter(zb2, size=3)
        zb2[empty] = filled[empty]
    zbuf = zb2.ravel()

    # ---- compose: sky, fog ----------------------------------------------------
    img = np.zeros((H * W, 3), np.float32)
    issky = zbuf == EMPTY
    du_ = (dir_u / nrm).ravel()
    dhe = (dir_e / nrm).ravel()
    dhn = (dir_n / nrm).ravel()
    yy = np.clip(du_, 0, 1)
    skycol = HOR[None, :] + (ZEN - HOR)[None, :] * (yy[:, None] ** 0.55)
    horiz = (1 - yy) ** 3
    dh = np.sqrt(dhe * dhe + dhn * dhn) + 1e-6
    w_ = np.maximum((dhe * WEST[0] + dhn * WEST[1]) / dh, 0)
    g_ = np.maximum((dhe * GLOW[0] + dhn * GLOW[1]) / dh, 0)
    skycol += np.array([0.85, 0.34, 0.16])[None, :] * (w_ ** 5 * horiz * 0.55)[:, None]
    skycol += np.array([0.9, 0.55, 0.3])[None, :] * (g_ ** 3 * horiz * 0.30)[:, None]
    skycol += HOR[None, :] * (horiz * 0.12)[:, None]
    img[issky] = skycol[issky]
    # stars
    sky_idx = np.flatnonzero(issky & (du_ > 0.02))
    stars = rng.choice(sky_idx, size=min(2200, sky_idx.size), replace=False)
    img[stars] += 0.55
    del skycol, yy, horiz, w_, g_, dh, dhe, dhn

    geo = ~issky
    d = (zbuf[geo] >> np.int64(24)).astype(np.float32) / 8
    r = ((zbuf[geo] >> np.int64(16)) & np.int64(255)).astype(np.float32) / 255
    g = ((zbuf[geo] >> np.int64(8)) & np.int64(255)).astype(np.float32) / 255
    bl = (zbuf[geo] & np.int64(255)).astype(np.float32) / 255
    fog = (1 - np.exp(-(d * FOG_D) ** 1.6)) * 0.85
    col = np.stack([r, g, bl], 1)
    img[geo] = col + (HOR[None, :] - col) * fog[:, None]
    del col, r, g, bl, fog

    img = img.reshape(H, W, 3)

    # ---- paint the burst -------------------------------------------------------
    if paint_burst:
        from scipy.ndimage import gaussian_filter
        NP_ = 4200
        zr = rng.random(NP_) * 2 - 1
        th = rng.random(NP_) * np.pi * 2
        sr = np.sqrt(1 - zr * zr)
        m = 0.55 + 0.45 * np.cbrt(rng.random(NP_))
        dirs = np.stack([sr * np.cos(th) * m, sr * np.sin(th) * m, zr * m], 1)
        rnd = rng.random(NP_)
        R = 90 + 0.32 * burst_h
        k, tb = 1.6, args.t
        v0 = R * k / (1 - np.exp(-k * 1.1))
        tau = (1 - np.exp(-k * tb)) / k
        ppos = np.array([be, bn, burst_h])[None, :] + dirs * v0 * tau
        ppos[:, 2] -= (11 + 9 * rnd) * tb * tb
        v = ppos - cam[None, :]
        zc = v @ fwd
        okf = zc > 1
        xc = v[okf] @ right
        yc = v[okf] @ up
        zc = zc[okf]
        px = (W / 2 + xc / zc * f_px).astype(np.int64)
        py = (H / 2 - yc / zc * f_px).astype(np.int64)
        ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        px, py, zc = px[ok], py[ok], zc[ok]
        scene_d = (zbuf[py * W + px] >> np.int64(24)).astype(np.float32) / 8
        vis = zc < scene_d + 4.0          # depth-test sparks vs the cloud
        px, py = px[vis], py[vis]
        rr = rnd[okf][ok][vis]
        ca, cb_ = np.array(GOLD[0]), np.array(GOLD[1])
        pc = ca[None, :] + (cb_ - ca)[None, :] * rr[:, None]
        layer = np.zeros((H, W, 3), np.float32)
        np.add.at(layer, (py, px), pc * 2.2)
        sparks = gaussian_filter(layer, [args.ss * 1.1, args.ss * 1.1, 0])
        bloom = gaussian_filter(layer, [args.ss * 8, args.ss * 8, 0])
        img += sparks * 2.2 + bloom * 1.1
        print(f"painted burst: {vis.sum()}/{NP_} sparks visible from here")

    # ---- downsample + save -----------------------------------------------------
    ss = args.ss
    img = img.reshape(H // ss, ss, W // ss, ss, 3).mean((1, 3))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    plt.imsave(args.out, np.clip(img, 0, 1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
