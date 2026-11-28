"""
Sweden autumn phenology animation, version 2
--------------------------------------------
Vertical 1080 x 1920 MP4, 1 September - 7 November by default.

What changed from v1
- Colour is blended by the BROADLEAF FRACTION of each cell instead of one hard
  class per pixel, so gold fades in smoothly rather than appearing as patches.
- MODIS dates are smoothed (masked Gaussian) and gaps are filled.
- Hillshade relief from an elevation band sits under the colour.
- Lakes and county (lan) borders are drawn on top as crisp vector overlays.
- Darker, less saturated palette. No tree drawing.

Run a synthetic prototype (downloads Natural Earth boundaries on first run):
    python phenology_v2.py

Run with real data from sweden_autumn_export_v2.js (6-band GeoTIFF, EPSG:3006):
    python phenology_v2.py --tif sweden_autumn_v2.tif --out sweden_autumn_v2.mp4

Quick draft (4x faster):
    python phenology_v2.py --res 1000 --fpd 2

Expected TIFF bands:
    1 green day-of-year   2 dormancy day-of-year   3 broadleaf fraction (0-1)
    4 conifer fraction    5 water fraction         6 elevation (m)

Dependencies:
    conda install -c conda-forge numpy pillow rasterio fiona pyproj ffmpeg
Synthetic data is illustrative only, not an observed MODIS product.
"""

import argparse
import datetime
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

# ---------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------

parser = argparse.ArgumentParser(description="Render a Sweden autumn phenology animation (v2).")
parser.add_argument("--tif", help="6-band GeoTIFF from sweden_autumn_export_v2.js.")
parser.add_argument("--boundary", help="Countries boundary file containing Sweden (GeoJSON/shapefile).")
parser.add_argument("--lakes", help="Lakes polygons (default: Natural Earth 10m lakes).")
parser.add_argument("--counties", help="County polygons (default: Natural Earth admin-1).")
parser.add_argument("--no-lakes", action="store_true")
parser.add_argument("--no-counties", action="store_true")
parser.add_argument("--out", default="sweden_autumn_v2.mp4")
parser.add_argument("--start", type=int, default=244, help="Start day of year (244 = 1 Sep).")
parser.add_argument("--end", type=int, default=311, help="End day of year (311 = 7 Nov).")
parser.add_argument("--fpd", type=int, default=6, help="Video frames per day.")
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--hold", type=float, default=2.5, help="Final-frame hold in seconds.")
parser.add_argument("--res", type=float, default=500.0, help="Grid cell size in metres (500 default, 1000 = fast draft).")
parser.add_argument("--smooth", type=float, default=1500.0, help="Date smoothing radius in metres (0 = off).")
parser.add_argument("--gamma", type=float, default=0.75,
                    help="Display weighting of broadleaf share: <1 makes low shares more visible, 1 = strict.")
parser.add_argument("--lead", type=float, default=8.0, help="Days before mid-greendown that colour starts to shift.")
parser.add_argument("--relief", type=float, default=3.0, help="Vertical exaggeration of the hillshade.")
parser.add_argument("--years", type=int, default=10, help="Number of years in the average (label only).")
parser.add_argument("--write-test-tif", help="Write the synthetic data as an export-format TIFF and exit.")
args = parser.parse_args()

if not (1 <= args.start <= 365 and 1 <= args.end <= 365) or args.end <= args.start:
    raise ValueError("--start/--end must be days of year with end > start.")
if min(args.fpd, args.fps) < 1 or args.res <= 0 or args.hold < 0:
    raise ValueError("--fpd, --fps and --res must be positive; --hold cannot be negative.")

ffmpeg = shutil.which("ffmpeg")
if ffmpeg is None:
    raise RuntimeError("FFmpeg not found on PATH. Run: conda install -c conda-forge ffmpeg")

# ---------------------------------------------------------------------
# Grid: SWEREF 99 TM (EPSG:3006), metres. Keep in sync with the Earth Engine script.
# ---------------------------------------------------------------------

from pyproj import Transformer  # noqa: E402
from rasterio.transform import from_bounds  # noqa: E402

MAP_CRS = "EPSG:3006"
X0, X1 = 240_000.0, 950_000.0
Y0, Y1 = 6_120_000.0, 7_700_000.0
GRID_W = int(round((X1 - X0) / args.res))
GRID_H = int(round((Y1 - Y0) / args.res))
GRID_TRANSFORM = from_bounds(X0, Y0, X1, Y1, GRID_W, GRID_H)

_to_lonlat = Transformer.from_crs(MAP_CRS, "EPSG:4326", always_xy=True)
_to_map = Transformer.from_crs("EPSG:4326", MAP_CRS, always_xy=True)
_xc = X0 + (np.arange(GRID_W) + 0.5) * (X1 - X0) / GRID_W
_yc = Y1 - (np.arange(GRID_H) + 0.5) * (Y1 - Y0) / GRID_H
LON, LAT = _to_lonlat.transform(*np.meshgrid(_xc, _yc))
LON = LON.astype("float32")
LAT = LAT.astype("float32")

SCRIPT_DIR = Path(__file__).resolve().parent
NE_BASE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
LONLAT_BBOX = (10.0, 54.5, 25.5, 70.5)


def obtain(argument, filename, label, required=True):
    """Return a local path for a vector file, downloading Natural Earth if needed."""
    if argument:
        path = Path(argument).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"{label} file not found: {path}")
        return path
    path = SCRIPT_DIR / filename
    if path.exists():
        return path
    print(f"Downloading {label} ({filename})...")
    try:
        urllib.request.urlretrieve(NE_BASE + filename, path)
    except Exception as exc:
        if path.exists():
            path.unlink()
        if required:
            raise RuntimeError(f"Could not download {label}. Download it manually and pass the matching option.") from exc
        print(f"  WARNING: could not download {label}; continuing without it.")
        return None
    return path


def read_geometries(path, keep=None):
    """Read geometries intersecting the Sweden bbox, projected to EPSG:3006. No Shapely."""
    import fiona
    from rasterio.warp import transform_geom

    out = []
    with fiona.open(path) as src:
        crs = src.crs_wkt or "EPSG:4326"
        for feature in src.filter(bbox=LONLAT_BBOX):
            props = feature.get("properties") or {}
            if keep and not keep(props):
                continue
            geom = feature.get("geometry")
            if geom is not None:
                out.append(transform_geom(crs, MAP_CRS, geom))
    return out


def is_sweden(props):
    names = [props.get(k) for k in ("ADMIN", "admin", "NAME", "NAME_EN", "SOVEREIGNT", "sovereignt")]
    return any(str(v).strip().lower() == "sweden" for v in names if v)


def polygons(geom):
    if geom["type"] == "Polygon":
        yield geom["coordinates"]
    elif geom["type"] == "MultiPolygon":
        yield from geom["coordinates"]


def sweden_mask(boundary_path):
    from rasterio.features import geometry_mask

    geoms = read_geometries(boundary_path, keep=is_sweden)
    if not geoms:
        raise ValueError("No Sweden feature found in the boundary file.")
    mask = geometry_mask(geoms, out_shape=(GRID_H, GRID_W), transform=GRID_TRANSFORM, invert=True)
    if not mask.any():
        raise ValueError("The Sweden boundary does not overlap the grid.")
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        print("WARNING: Sweden touches the grid edge. Widen X0/X1/Y0/Y1 (and in the .js script).")
    return mask


# ---------------------------------------------------------------------
# Small image-processing helpers (numpy only)
# ---------------------------------------------------------------------

def blur(a, sigma):
    """Separable Gaussian blur; sigma in cells."""
    if sigma < 0.1:
        return a
    r = int(np.ceil(3 * sigma))
    taps = range(-r, r + 1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k = (k / k.sum()).astype("float32")
    for axis in (0, 1):
        out = np.zeros_like(a)
        for shift, w in zip(taps, k):
            out += w * np.roll(a, shift, axis=axis)
        a = out
    return a


def masked_smooth(a, valid, sigma):
    """Gaussian smoothing that ignores invalid cells; NaN where nothing valid is near."""
    num = blur(np.where(valid, a, 0).astype("float32"), sigma)
    den = blur(valid.astype("float32"), sigma)
    return np.where(den > 1e-3, num / np.maximum(den, 1e-3), np.nan).astype("float32")


def fill_gaps(a, land):
    """Fill NaN cells inside land with progressively wider smoothing."""
    out = a.copy()
    for sigma in (4, 12, 30):
        missing = land & ~np.isfinite(out)
        if not missing.any():
            break
        sm = masked_smooth(out, np.isfinite(out), sigma)
        take = missing & np.isfinite(sm)
        out[take] = sm[take]
    still = land & ~np.isfinite(out)
    if still.any():
        out[still] = np.nanmedian(out[land & np.isfinite(out)])
    return out


def hillshade(elev, cell, exaggeration, azimuth=315.0, altitude=40.0):
    """Lambert hillshade. Returns a multiplier, 1 on flat ground."""
    grow, gcol = np.gradient(elev * exaggeration, cell)      # rows run southwards
    normal = np.dstack((-gcol, grow, np.ones_like(elev)))
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    az, alt = np.radians(azimuth), np.radians(altitude)
    light = np.array((np.sin(az) * np.cos(alt), np.cos(az) * np.cos(alt), np.sin(alt)), dtype="float32")
    shade = np.clip(normal @ light, 0, 1) / np.sin(alt)
    return np.clip(1 + (shade - 1) * 1.1, 0.5, 1.45).astype("float32")


# ---------------------------------------------------------------------
# Synthetic prototype data (illustrative only)
# ---------------------------------------------------------------------

def _hash(x, y):
    n = np.sin(x * 127.1 + y * 311.7) * 43758.5453
    return n - np.floor(n)


def _vnoise(x, y):
    xi, yi = np.floor(x), np.floor(y)
    xf, yf = x - xi, y - yi
    u, v = xf * xf * (3 - 2 * xf), yf * yf * (3 - 2 * yf)
    mix = lambda p, q, t: p + (q - p) * t
    return mix(mix(_hash(xi, yi), _hash(xi + 1, yi), u), mix(_hash(xi, yi + 1), _hash(xi + 1, yi + 1), u), v)


def noise(x, y):
    return (0.65 * _vnoise(x, y) + 0.35 * _vnoise(x * 2.3, y * 2.3)).astype("float32")


def synthetic_arrays():
    """Raw arrays in the same form as the Earth Engine export."""
    print("Generating synthetic demonstration data...")
    north = np.clip((LAT - 61.5) / 3.0, 0, 1)
    west = np.clip((18.5 - LON) / 4.0, 0, 1)
    mountain = north * west * (0.6 + 0.8 * noise(LON * 1.5, LAT * 1.5))
    ridged = 1 - np.abs(2 * noise(LON * 4, LAT * 4) - 1)
    elev = mountain * 1500 * (0.3 + 0.7 * ridged) + 120 * noise(LON * 3, LAT * 3)

    green = 262 + (69 - LAT) * 2.4 - mountain * 14 + (noise(LON * 5, LAT * 5) - 0.5) * 7
    dorm = green + 19 + (noise(LON * 4 + 3, LAT * 4) - 0.5) * 6

    share = np.where(LAT < 58, 0.45, np.where(LAT < 61, 0.28, 0.22))
    share = np.where(mountain > 0.35, 0.80, share)
    broad = np.clip(share + (noise(LON * 7 + 9, LAT * 7 + 4) - 0.5) * 0.5, 0, 1)
    treeline = np.clip((elev - 650) / 350, 0, 1)
    farm = np.clip((58.8 - LAT) / 2.0, 0, 1) * 0.5 * noise(LON * 5, LAT * 5)
    broad = broad * (1 - treeline) * (1 - farm)
    conif = np.clip(1 - broad - 0.12, 0, 1) * (1 - treeline) * (1 - farm)
    water = np.zeros_like(broad)
    return [a.astype("float32") for a in (green, dorm, broad, conif, water, elev)]


def write_test_tif(path, arrays):
    import rasterio
    with rasterio.open(path, "w", driver="GTiff", height=GRID_H, width=GRID_W, count=6, dtype="float32",
                       crs=MAP_CRS, transform=GRID_TRANSFORM) as dst:
        for i, a in enumerate(arrays, start=1):
            dst.write(a, i)
    print(f"Wrote test TIFF: {path}")


# ---------------------------------------------------------------------
# Real GeoTIFF loader
# ---------------------------------------------------------------------

def load_tif(path):
    import rasterio
    from rasterio.warp import Resampling, reproject

    print(f"Reading GeoTIFF: {path}")
    with rasterio.open(path) as src:
        if src.count < 6:
            raise ValueError("The GeoTIFF needs 6 bands (see the docstring). Re-run the v2 Earth Engine export.")
        if src.crs is None:
            raise ValueError("The GeoTIFF has no CRS.")

        def warp(index, src_nodata, fill):
            dst = np.full((GRID_H, GRID_W), fill, dtype="float32")
            reproject(source=rasterio.band(src, index), destination=dst, src_transform=src.transform,
                      src_crs=src.crs, src_nodata=src_nodata, dst_transform=GRID_TRANSFORM, dst_crs=MAP_CRS,
                      dst_nodata=fill, resampling=Resampling.bilinear, init_dest_nodata=True)
            return dst

        green = warp(1, 0, np.nan)
        dorm = warp(2, 0, np.nan)
        broad, conif, water, elev = (warp(i, None, 0.0) for i in (3, 4, 5, 6))
    return [green, dorm, broad, conif, water, elev]


# ---------------------------------------------------------------------
# Prepare data
# ---------------------------------------------------------------------

boundary_file = obtain(args.boundary, "ne_10m_admin_0_countries.geojson", "country boundaries")
print(f"Reading administrative boundary: {boundary_file}")
MASK = sweden_mask(boundary_file)

if args.write_test_tif:
    write_test_tif(args.write_test_tif, synthetic_arrays())
    raise SystemExit(0)

if args.tif:
    RAW = load_tif(args.tif)
    DATA_MODE = "REAL"
else:
    RAW = synthetic_arrays()
    DATA_MODE = "SYNTHETIC"
G_RAW, D_RAW, B_RAW, C_RAW, W_RAW, E_RAW = RAW

# Dates: smooth, then fill gaps (far north and fjall often have no MODIS autumn date)
valid_dates = (np.isfinite(G_RAW) & np.isfinite(D_RAW) & (G_RAW >= 150) & (G_RAW <= 365)
               & (D_RAW > G_RAW) & (D_RAW <= 365))
sigma_cells = args.smooth / args.res
G = fill_gaps(masked_smooth(G_RAW, valid_dates, sigma_cells), MASK)
D = fill_gaps(masked_smooth(D_RAW, valid_dates, sigma_cells), MASK)
G = np.nan_to_num(G, nan=280.0).astype("float32")     # cells outside Sweden: any finite value
D = np.nan_to_num(D, nan=300.0).astype("float32")
DUR = np.clip(D - G, 8, 60).astype("float32")
gap_share = float((MASK & ~valid_dates).sum()) / float(MASK.sum())
print(f"Land cells without a MODIS date (filled by smoothing): {gap_share:.1%}")

# Cover fractions -> static blend weights
B = np.clip(np.nan_to_num(B_RAW), 0, 1).astype("float32")
C = np.clip(np.nan_to_num(C_RAW), 0, 1).astype("float32")
Wt = np.clip(np.nan_to_num(W_RAW), 0, 1).astype("float32")
O = np.clip(1 - B - C - Wt, 0, 1).astype("float32")
Bd = (B ** args.gamma).astype("float32")
total = Bd + C + O + Wt
O = np.where(total < 1e-4, np.float32(1.0), O).astype("float32")
total = np.where(total < 1e-4, np.float32(1.0), total).astype("float32")
WB, WC, WO, WW = ((x / total).astype("float32") for x in (Bd, C, O, Wt))
print(f"Mean broadleaf share on land: {float(B[MASK].mean()):.1%}")

# Relief
ELEV = blur(np.nan_to_num(E_RAW).astype("float32"), 1.0)
SHADE = hillshade(ELEV, args.res, args.relief) * 0.95

# "% of broadleaf canopy turning": weighted by broadleaf fraction
_sel = MASK & (B > 0.02)
_order = np.argsort(G[_sel])
SORTED_G = G[_sel][_order]
CUM_W = np.cumsum(B[_sel][_order])

# ---------------------------------------------------------------------
# Colours (darker, muted)
# ---------------------------------------------------------------------

def rgb(*v):
    return np.array(v, dtype="float32")


GREEN = rgb(70, 102, 58)
GOLD = rgb(206, 164, 66)
SOUTH_PEAK = rgb(184, 106, 58)
RUSSET = rgb(150, 80, 52)
BARE = rgb(92, 76, 64)
EVERGREEN = rgb(26, 50, 42)
OPEN_LAND = rgb(150, 142, 120)
WATER = rgb(16, 34, 58)

PEAK = (GOLD + (SOUTH_PEAK - GOLD) * np.clip((60 - LAT) / 5, 0, 1)[..., None]).astype("float32")
STATIC = (WC[..., None] * EVERGREEN + WO[..., None] * OPEN_LAND + WW[..., None] * WATER).astype("float32")
WB3 = WB[..., None].astype("float32")
SHADE3 = SHADE[..., None]
ALPHA = MASK.astype("uint8") * 255

# free large temporaries (matters at 500 m on machines with limited RAM)
del RAW, G_RAW, D_RAW, B_RAW, C_RAW, W_RAW, E_RAW, ELEV, LON, LAT, valid_dates, Bd, total, O, C, Wt
import gc  # noqa: E402
gc.collect()


def lerp_step(base, target, amount):
    return base + (target - base) * amount[..., None]


def paint(day):
    p = np.clip((day - (G - args.lead)) / (DUR + args.lead), 0, 1)
    leaf = np.broadcast_to(GREEN, PEAK.shape)
    leaf = lerp_step(leaf, PEAK, np.clip(p / 0.30, 0, 1))
    leaf = lerp_step(leaf, RUSSET, np.clip((p - 0.30) / 0.40, 0, 1))
    leaf = lerp_step(leaf, BARE, np.clip((p - 0.70) / 0.30, 0, 1))
    colour = (leaf * WB3 + STATIC) * SHADE3
    image = np.dstack((np.clip(colour, 0, 255).astype("uint8"), ALPHA))
    idx = np.searchsorted(SORTED_G, day, side="right")
    pct = float(CUM_W[idx - 1] / CUM_W[-1]) if idx > 0 and CUM_W.size else 0.0
    return Image.fromarray(image, "RGBA"), pct


# ---------------------------------------------------------------------
# Video layout
# ---------------------------------------------------------------------

VIDEO_W, VIDEO_H = 1080, 1920
MAP_H = 1400
MAP_W = int(round(MAP_H * GRID_W / GRID_H))      # exact grid aspect: no stretching
MAP_X = VIDEO_W - MAP_W - 36
MAP_Y = 300


def find_font(candidates, size):
    for c in candidates:
        if os.path.exists(c):
            return ImageFont.truetype(c, size)
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


SERIF_BOLD = ["C:/Windows/Fonts/georgiab.ttf", "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", "C:/Windows/Fonts/arialbd.ttf"]
SANS = ["C:/Windows/Fonts/arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
SANS_ITALIC = ["C:/Windows/Fonts/ariali.ttf", "/System/Library/Fonts/Supplemental/Arial Italic.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"] + SANS

TITLE_FONT = find_font(SERIF_BOLD, 104)
DATE_FONT = find_font(SERIF_BOLD, 108)
PERCENT_FONT = find_font(SERIF_BOLD, 62)
WATERMARK_FONT = find_font(SANS_ITALIC, 27)
SUBTITLE_FONT = find_font(SANS, 29)
BODY_FONT = find_font(SANS, 27)
NOTE_FONT = find_font(SANS, 24)
SMALL_FONT = find_font(SANS, 22)
CITY_FONT = find_font(SANS, 23)
LEGEND_FONT = find_font(SANS, 26)

_v = np.linspace(0, 1, VIDEO_H, dtype="float32")[:, None, None]
BACKGROUND = Image.fromarray(np.broadcast_to(
    np.array([9, 18, 32], "float32") * (1 - _v) + np.array([17, 34, 54], "float32") * _v,
    (VIDEO_H, VIDEO_W, 3)).astype("uint8"), "RGB")

CITIES = [("Kiruna", 20.2, 67.85), ("Umeå", 20.26, 63.83), ("Östersund", 14.64, 63.18),
          ("Stockholm", 18.07, 59.33), ("Göteborg", 11.97, 57.71), ("Malmö", 13.0, 55.6)]

TEXT_MUTED = (165, 179, 194)
TEXT_WATERMARK = (104, 124, 148)
TEXT_BRIGHT = (241, 240, 232)
ACCENT = (222, 176, 70)


def doy_date(day):
    d = datetime.datetime(2023, 1, 1) + datetime.timedelta(days=float(day) - 1)
    return d.strftime("%d %b").upper()


def lonlat_to_video(lon, lat):
    x, y = _to_map.transform(lon, lat)
    return MAP_X + (x - X0) / (X1 - X0) * MAP_W, MAP_Y + (Y1 - y) / (Y1 - Y0) * MAP_H


# ---------------------------------------------------------------------
# Static vector overlays: lakes and county borders (drawn once)
# ---------------------------------------------------------------------

def build_overlay():
    SS = 2                                        # supersampling for smooth thin lines
    W2, H2 = MAP_W * SS, MAP_H * SS
    sx, sy = W2 / (X1 - X0), H2 / (Y1 - Y0)
    px = lambda ring: [((p[0] - X0) * sx, (Y1 - p[1]) * sy) for p in ring]
    land = Image.fromarray(ALPHA).resize((MAP_W, MAP_H), Image.Resampling.LANCZOS)
    overlay = Image.new("RGBA", (MAP_W, MAP_H), (0, 0, 0, 0))

    if not args.no_counties:
        path = obtain(args.counties, "ne_10m_admin_1_states_provinces.geojson", "county borders", required=False)
        if path:
            geoms = read_geometries(path, keep=is_sweden)
            print(f"County polygons: {len(geoms)}")
            lines = Image.new("L", (W2, H2), 0)
            d = ImageDraw.Draw(lines)
            for g in geoms:
                for poly in polygons(g):
                    for ring in poly:
                        d.line(px(ring), fill=255, width=SS)
            lines = lines.resize((MAP_W, MAP_H), Image.Resampling.LANCZOS).point(lambda v: int(v * 0.32))
            layer = Image.new("RGBA", (MAP_W, MAP_H), (196, 208, 224, 0))
            layer.putalpha(ImageChops.multiply(lines, land))
            overlay = Image.alpha_composite(overlay, layer)

    if not args.no_lakes:
        path = obtain(args.lakes, "ne_10m_lakes.geojson", "lakes", required=False)
        if path:
            geoms = read_geometries(path)
            print(f"Lake polygons in bbox: {len(geoms)}")
            lakes = Image.new("L", (W2, H2), 0)
            d = ImageDraw.Draw(lakes)
            for g in geoms:
                for poly in polygons(g):
                    for i, ring in enumerate(poly):
                        d.polygon(px(ring), fill=255 if i == 0 else 0)
            lakes = lakes.resize((MAP_W, MAP_H), Image.Resampling.LANCZOS)
            layer = Image.new("RGBA", (MAP_W, MAP_H), tuple(int(c) for c in WATER) + (0,))
            layer.putalpha(ImageChops.multiply(lakes, land))
            overlay = Image.alpha_composite(overlay, layer)
    return overlay


OVERLAY = build_overlay()


# ---------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------

def draw_city_labels(draw):
    for name, lon, lat in CITIES:
        x, y = lonlat_to_video(lon, lat)
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(245, 242, 230))
        draw.text((x + 11, y - 15), name, font=CITY_FONT, fill=(245, 242, 230),
                  stroke_width=2, stroke_fill=(10, 20, 34))


def draw_legend(draw, x=72, y=730):
    draw.text((x, y), "CANOPY", font=SMALL_FONT, fill=TEXT_WATERMARK)
    items = [(GREEN, "Green"), (GOLD, "Gold"), (RUSSET, "Russet"), (BARE, "Bare"),
             (EVERGREEN, "Evergreen"), (OPEN_LAND, "Open land"), (WATER, "Water")]
    for i, (colour, label) in enumerate(items):
        top = y + 48 + i * 52
        draw.rounded_rectangle((x, top, x + 54, top + 22), radius=6,
                               fill=tuple(int(c) for c in colour), outline=(60, 78, 100))
        draw.text((x + 76, top - 5), label, font=LEGEND_FONT, fill=TEXT_MUTED)


def draw_timeline(draw, day):
    x0, x1, y = 70, 1010, 1810
    draw.line((x0, y, x1, y), fill=(48, 65, 87), width=5)
    for label, d in (("SEP", 244), ("OCT", 274), ("NOV", 305)):
        if args.start <= d <= args.end:
            x = x0 + (d - args.start) / (args.end - args.start) * (x1 - x0)
            draw.line((x, y - 10, x, y + 10), fill=(150, 164, 182), width=3)
            draw.text((x - 20, y + 20), label, font=SMALL_FONT, fill=(150, 164, 182))
    cx = x0 + (day - args.start) / (args.end - args.start) * (x1 - x0)
    draw.ellipse((cx - 12, y - 12, cx + 12, y + 12), fill=ACCENT)


def render_frame(day):
    image = BACKGROUND.copy()
    draw = ImageDraw.Draw(image)

    layer, pct = paint(day)
    layer = layer.resize((MAP_W, MAP_H), Image.Resampling.LANCZOS)
    image.paste(layer, (MAP_X, MAP_Y), layer)
    image.paste(OVERLAY, (MAP_X, MAP_Y), OVERLAY)

    draw.text((66, 62), "SWEDEN", font=TITLE_FONT, fill=(240, 240, 235))
    draw.text((72, 188), f"The typical autumn, {args.years} years of phenology",
              font=WATERMARK_FONT, fill=TEXT_WATERMARK)

    draw.text((70, 310), doy_date(day), font=DATE_FONT, fill=TEXT_BRIGHT)
    draw.text((73, 446), f"{round(pct * 100):02d}%", font=PERCENT_FONT, fill=ACCENT)
    draw.text((75, 524), "of the broadleaf canopy", font=BODY_FONT, fill=TEXT_MUTED)
    draw.text((75, 560), "has reached its turning date", font=BODY_FONT, fill=TEXT_MUTED)

    draw_legend(draw)
    draw_city_labels(draw)

    draw.text((70, 1235), "FROM GREEN TO GOLD", font=SUBTITLE_FONT, fill=(214, 180, 100))
    for i, line in enumerate(("Brighter colour: more birch", "and other broadleaf trees.",
                              "Dark green: spruce and pine,", "which stay green all autumn.")):
        draw.text((70, 1285 + i * 34), line, font=NOTE_FONT, fill=TEXT_MUTED)

    draw_timeline(draw, day)

    if DATA_MODE == "SYNTHETIC":
        line1 = "VISUAL PROTOTYPE  -  SYNTHETIC DATA, NOT MODIS OBSERVATIONS"
    else:
        line1 = "Timing: NASA MODIS MCD12Q2 (500 m).  Colour: broadleaf share per cell."
    draw.text((70, 1858), line1, font=SMALL_FONT, fill=(116, 133, 153))
    draw.text((70, 1886), "Relief: GMTED2010.  Lakes and counties: Natural Earth.", font=SMALL_FONT, fill=(116, 133, 153))
    return image


# ---------------------------------------------------------------------
# Encode
# ---------------------------------------------------------------------

def main():
    print(f"Data mode: {DATA_MODE}")
    print(f"Grid: {GRID_W} x {GRID_H} cells at {args.res:g} m ({MAP_CRS}); map area {MAP_W} x {MAP_H}px")
    print(f"Output: {args.out}")
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{VIDEO_W}x{VIDEO_H}", "-r", str(args.fps), "-i", "-", "-an",
           "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", args.out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        steps = int(round((args.end - args.start) * args.fpd))
        for i in range(steps + 1):
            proc.stdin.write(render_frame(args.start + i / args.fpd).convert("RGB").tobytes())
            if i % 30 == 0:
                print(f"  frame {i} / {steps}", flush=True)
        last = render_frame(args.end).convert("RGB").tobytes()
        for _ in range(int(round(args.hold * args.fps))):
            proc.stdin.write(last)
    except BrokenPipeError as exc:
        raise RuntimeError("FFmpeg stopped accepting frames. Check that it supports libx264.") from exc
    finally:
        if proc.stdin:
            proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("FFmpeg failed.")
    print(f"Successfully rendered: {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()