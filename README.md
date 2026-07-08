# fireworks

Two related tools for scouting a fireworks show over Lady Bird Lake (Austin,
TX) from lidar point clouds: a **viewshed analysis** (where can you actually
see the burst from?) and a **walkable 3D preview** (stroll the corridor and
watch a simulated show, or render a photo-real still of any pose). All
linear units are US survey feet — the source LAZ tiles are
NAD83(2011) Texas Central (ftUS) + NAVD88 (ftUS).

Source data: TxGIO stratmap LAZ tiles (download from TxGIO DataHub,
data.geographic.texas.gov, category=Lidar; draw-search a box from Barton
Springs Pool east to Auditorium Shores).

`pip install -r requirements.txt`

## Viewshed analysis

`fireworks_viewshed.py` builds a max-z surface (DSM: terrain + buildings +
canopy) directly from the LAZ tiles, then for a grid of candidate observer
locations, ray-marches to the burst point at several burst heights to find
the minimum height visible from each spot.

```sh
python fireworks_viewshed.py "path/to/tiles/*.laz"
# -> viewshed_full.png (heatmap), viewshed_full.npz (arrays + georeferencing)
```

Burst location, tested burst heights, and observer-grid/DSM resolution are
constants at the top of the file — edit and re-run rather than passing flags.

Drape the result on an interactive satellite/street map:

```sh
python overlay_map.py viewshed_full.npz
# -> viewshed_full_map.html
```

## Walkable 3D preview

`export_walk.py` reads the same LAZ tiles, crops to a corridor box, and
writes a compact binary + JSON manifest for the browser: class-aware voxel
subsampling (dense for vegetation/buildings, coarse for ground), a walking-
height ground grid, and burst/spawn points, all in a local float32-safe
frame (recentered on an origin — raw State Plane coordinates are too large
for float32 precision on the GPU).

```sh
python export_walk.py "path/to/tiles/*.laz" --out fireworks_walk/data
# add --cap / --box to change the point budget or corridor extent
```

Then serve `fireworks_walk/` with any static file server and open
`index.html` (append `?full=1` to load an uncapped export from
`fireworks_walk/data_full/`, if you exported one).

Controls: `WASD` move · `Shift` run · `F` fly · `Space`/`C` up/down ·
`T` next spot · `1`-`6` burst height · `L` launch · `0` finale ·
`N` map (click to teleport) · `P` save camera pose · `B` beacon · `M` sound ·
`-`/`=` point size · `[`/`]` density · `H` toggle help.

### Photo mode

`photo_full.py` re-renders one frame at full resolution using every raw
lidar point in the corridor (no voxel dedup, no cap) — the live viewer can't
afford this, but it reproduces exactly what you saw, from a pose saved with
the `P` key:

```sh
python photo_full.py photo_pose.json --out photo.png
python photo_full.py --at 30.26630 -97.75860 --look-burst --h 500
```

## Layout

- `fireworks_viewshed.py`, `overlay_map.py` — viewshed analysis + map overlay
- `export_walk.py` — LAZ → `fireworks_walk/data*` binary export
- `photo_full.py` — offline full-resolution photo-mode renderer; depends on
  `export_walk.py` for its `colorize`/`DROP_CLS` helpers
- `fireworks_walk/` — the three.js walkable viewer (`index.html` +
  vendored `three.module.min.js`); `data/` and `data_full/` are generated
  exports, not tracked (see `.gitignore`)
- `plan.txt` — the original design brief, including three non-obvious
  gotchas (float32 precision, point-cloud under-occlusion, DTM-vs-DSM) worth
  reading before changing the export or viewer

An earlier viewshed pipeline (`viewshed_analysis.py` + `create_map.py`,
driven by downloaded DEM GeoTIFFs via `rasterio`) has been superseded by
`fireworks_viewshed.py`, which builds the DSM straight from the LAZ tiles;
those files and their `dem_temp/`/`output/` data are excluded from this repo
(see `.gitignore`) but left on disk for reference.

## See also

`point-cloud-viz` is a sibling project: a general-purpose WebGPU point cloud
viewer whose GPU compute-rasterizer (`viewer/js/raster.js`) is a port of this
repo's `photo_full.py` algorithm.

## License

MIT — see `LICENSE`.
