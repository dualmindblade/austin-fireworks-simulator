#!/usr/bin/env python3
"""
Drape viewshed.npz onto an interactive web map (OpenStreetMap / Esri imagery).

    pip install folium pyproj numpy matplotlib
    python overlay_map.py            # reads viewshed.npz, writes viewshed_map.html

Open viewshed_map.html in a browser; toggle layers, pan against satellite
imagery, click to read coordinates.
"""

import sys
import numpy as np
import folium
from folium.raster_layers import ImageOverlay
from pyproj import Transformer, CRS
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, colors

SRC = sys.argv[1] if len(sys.argv) > 1 else "viewshed.npz"
STEM = SRC[:-4] if SRC.endswith(".npz") else SRC

d = np.load(SRC, allow_pickle=True)
result = d["min_visible"]          # (nrows, ncols), NaN = never visible
ox, oy = d["ox"], d["oy"]          # projected grid axes
crs = CRS.from_wkt(str(d["crs"]))
bx, by = d["burst_xy"]

to_wgs = Transformer.from_crs(crs, CRS.from_epsg(4326), always_xy=True)
w, s = to_wgs.transform(ox.min(), oy.min())
e, n = to_wgs.transform(ox.max(), oy.max())
blon, blat = to_wgs.transform(bx, by)

# Render RGBA: colormap on values, fully transparent where NaN
vals = np.unique(result[np.isfinite(result)])
if vals.size == 0:
    raise SystemExit("No visible cells at any tested height - nothing to map.")
bounds_v = list(vals) + [vals.max() * 1.2]
cmap = plt.get_cmap("RdYlGn_r", len(vals))
norm = colors.BoundaryNorm(bounds_v, cmap.N)
rgba = cmap(norm(result))
rgba[..., 3] = np.where(np.isfinite(result), 0.65, 0.0)
# folium ImageOverlay expects row 0 = north; our row 0 = south
rgba = np.flipud(rgba)
plt.imsave(f"{STEM}_overlay.png", rgba)

zoom = 16 if (e - w) < 0.03 else 13
m = folium.Map(location=[(s + n) / 2, (w + e) / 2], zoom_start=zoom,
               tiles="OpenStreetMap")
folium.TileLayer(
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/"
          "World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attr="Esri World Imagery", name="Satellite").add_to(m)
ImageOverlay(image=f"{STEM}_overlay.png",
             bounds=[[s, w], [n, e]],
             name="Min visible burst height",
             opacity=1.0).add_to(m)
folium.Marker([blat, blon], tooltip="Assumed burst point",
              icon=folium.Icon(color="red", icon="star")).add_to(m)
folium.LayerControl().add_to(m)
m.add_child(folium.LatLngPopup())
m.save(f"{STEM}_map.html")

legend = ", ".join(f"{v:g}" for v in vals)
print(f"Wrote {STEM}_map.html (green=lowest visible burst; "
      f"tested heights present: {legend} [same units as your lidar CRS - "
      f"likely US ft for Texas State Plane])")
