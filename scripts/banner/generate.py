#!/usr/bin/env python3
"""Generate the animated GitHub profile banners for Somesh04-tech.

Run from the repository root:
    python scripts/banner/generate.py
"""

from __future__ import annotations

import html
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "assets/source/avatar.png"
ASSETS = ROOT / "assets"
LOGOS = Path(__file__).resolve().parent / "logos"
DATA = Path(__file__).resolve().parent / "data"

W, H = 1180, 610
LOOP_SECONDS = 14.2
INTRO_SECONDS = 3.2
TRAVELLER_COUNT = 900
SEED = 314159

ROWS = [
    ("Subject", "Somesh Padsalge"),
    ("Role", "AI/ML · Computer Vision · GeoAI"),
    ("Origin", "India"),
    ("Education", "B.Tech AI & DS · MGM Univ"),
    ("Minor", "Cybersecurity"),
    ("Status", "Building + Learning + Shipping"),
    ("Core.AI", "Python · PyTorch · TensorFlow"),
    ("Core.Vision", "OpenCV · YOLO · Segmentation"),
    ("Core.GeoAI", "SAR/EO · Prithvi EO V2 · QGIS"),
    ("Core.Raster", "Rasterio · Xarray · GDAL"),
    ("Core.Web", "Flask · Django · JS · SQL"),
    ("Achieve", "AISEHack ANRF · NIELIT ISEA"),
    ("Grid.Mail", "someshpadasalge01@gmail.com"),
    ("Grid.LinkedIn", "/in/somesh-padsalge"),
    ("Grid.GitHub", "Somesh04-tech"),
]

THEMES = {
    "dark": {
        "bg": "#0A101F",
        "panel": "#0D1628",
        "panel2": "#101B30",
        "line": "#25344C",
        "muted": "#8291A8",
        "text": "#DDE7F5",
        "portrait": "#38BDF8",
        "chrome": "#22D3EE",
        "accent": "#34D399",
        "shadow": "#02050B",
    },
    "light": {
        "bg": "#F6F8FA",
        "panel": "#FFFFFF",
        "panel2": "#EDF3F7",
        "line": "#CBD7E1",
        "muted": "#64748B",
        "text": "#172033",
        "portrait": "#0284C7",
        "chrome": "#0891B2",
        "accent": "#059669",
        "shadow": "#AAB7C4",
    },
}


def make_source_emblem() -> Image.Image:
    """Render a high-contrast shaded Earth-Observation globe + orbital satellite emblem."""
    SOURCE.parent.mkdir(parents=True, exist_ok=True)
    w, h = 408, 468
    cx, cy, r = 204.0, 248.0, 128.0

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (xx - cx) / r
    dy = (yy - cy) / r
    dist2 = dx * dx + dy * dy
    inside = dist2 <= 1.0

    # Lambertian sphere shading from upper-left light vector
    nz = np.sqrt(np.clip(1.0 - dist2, 0.0, 1.0))
    lx, ly, lz = -0.52, -0.48, 0.71
    diffuse = np.clip(dx * lx + dy * ly + nz * lz, 0.0, 1.0)
    limb = np.power(nz, 0.35)
    lum = np.where(inside, 38.0 + 205.0 * (0.28 * limb + 0.72 * diffuse), 0.0)

    # Subtle continent-like procedural patches on the sphere for rich dithering
    lon = np.arctan2(dx, nz + 1e-5)
    lat = np.arcsin(np.clip(dy, -1.0, 1.0))
    terrain = (
        np.sin(lon * 3.1 + 0.6) * np.cos(lat * 2.7 - 0.3)
        + 0.55 * np.sin(lon * 6.4 - lat * 4.2)
    )
    lum = np.where(inside & (terrain > 0.18), np.clip(lum * 1.18 + 18, 0, 255), lum * 0.86)

    # Graticule lines (latitude & longitude)
    lat_grid = np.abs(np.sin(lat * 6.0)) < 0.055
    lon_grid = np.abs(np.sin(lon * 6.0)) < 0.055
    lum = np.where(inside & (lat_grid | lon_grid), np.clip(lum + 55, 0, 255), lum)

    alpha = np.where(inside, 255.0, 0.0)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = np.uint8(np.clip(lum, 0, 255))
    rgba[..., 1] = np.uint8(np.clip(lum, 0, 255))
    rgba[..., 2] = np.uint8(np.clip(lum, 0, 255))
    rgba[..., 3] = np.uint8(alpha)
    img = Image.fromarray(rgba, "RGBA")

    d = ImageDraw.Draw(img)
    # Tilted orbital ring
    ring_pts: list[tuple[float, float]] = []
    tilt = -0.36
    rx, ry = 178.0, 58.0
    for i in range(181):
        t = i * math.tau / 180
        px = rx * math.cos(t)
        py = ry * math.sin(t)
        # Only draw front arc over the globe, and full back arc outside
        qx = cx + px * math.cos(tilt) - py * math.sin(tilt)
        qy = cy + px * math.sin(tilt) + py * math.cos(tilt)
        in_globe = ((qx - cx) ** 2 + (qy - cy) ** 2) < (r - 2) ** 2
        if py >= 0 or not in_globe:
            ring_pts.append((qx, qy))
        else:
            if len(ring_pts) > 1:
                d.line(ring_pts, fill=(235, 245, 255, 255), width=4)
            ring_pts = []
    if len(ring_pts) > 1:
        d.line(ring_pts, fill=(235, 245, 255, 255), width=4)

    # Orbiting satellite node at upper-right of the ring
    sx, sy = cx + 148 * math.cos(tilt), cy + 148 * math.sin(tilt) - 24
    d.rectangle((sx - 12, sy - 9, sx + 12, sy + 9), fill=(255, 255, 255, 255))
    d.rectangle((sx - 34, sy - 6, sx - 15, sy + 6), fill=(215, 230, 245, 255))
    d.rectangle((sx + 15, sy - 6, sx + 34, sy + 6), fill=(215, 230, 245, 255))
    # Radar scan cone toward globe
    d.polygon([(sx - 4, sy + 10), (sx - 42, sy + 72), (sx + 14, sy + 66)], fill=(190, 220, 245, 110))

    img.save(SOURCE, optimize=True)
    return img


def make_logos() -> dict[str, Image.Image]:
    """Create clean 400px black-on-transparent silhouette sources."""
    LOGOS.mkdir(parents=True, exist_ok=True)
    size = 400
    logos: dict[str, Image.Image] = {}

    # 1. Earth-Observation Satellite silhouette
    sat = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(sat)
    # Tilted solar wings + central bus + nadir antenna dish
    d.polygon([(52, 130), (146, 94), (168, 152), (74, 188)], fill="black")
    d.polygon([(232, 248), (326, 212), (348, 270), (254, 306)], fill="black")
    d.polygon([(158, 156), (222, 132), (246, 196), (182, 220)], fill="black")
    d.line([(135, 182), (265, 218)], fill="black", width=16)
    # Dish arc & signal waves
    d.arc((110, 200, 210, 300), start=20, end=160, fill="black", width=16)
    d.arc((88, 225, 232, 345), start=25, end=155, fill="black", width=12)
    d.ellipse((150, 234, 170, 254), fill="black")
    logos["satellite"] = sat

    # 2. Computer Vision detection reticle
    vision = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(vision)
    sw = 28
    # Four corner bounding-box brackets
    d.line([(68, 140), (68, 68), (140, 68)], fill="black", width=sw, joint="curve")
    d.line([(260, 68), (332, 68), (332, 140)], fill="black", width=sw, joint="curve")
    d.line([(68, 260), (68, 332), (140, 332)], fill="black", width=sw, joint="curve")
    d.line([(260, 332), (332, 332), (332, 260)], fill="black", width=sw, joint="curve")
    # Center lens ring & pupil
    d.ellipse((128, 128, 272, 272), outline="black", width=24)
    d.ellipse((174, 174, 226, 226), fill="black")
    logos["vision"] = vision

    # 3. </> code mark
    code = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(code)
    stroke = 42
    d.line([(154, 95), (66, 200), (154, 305)], fill="black", width=stroke, joint="curve")
    d.line([(246, 95), (334, 200), (246, 305)], fill="black", width=stroke, joint="curve")
    d.line([(225, 72), (174, 328)], fill="black", width=stroke)
    logos["code"] = code

    for name, image in logos.items():
        image.save(LOGOS / f"{name}.png", optimize=True)
    return logos


def floyd_steinberg(gray: np.ndarray) -> np.ndarray:
    """Serpentine 1-bit Floyd-Steinberg diffusion; True means a lit pixel."""
    work = gray.astype(np.float32) / 255.0
    out = np.zeros_like(work, dtype=bool)
    height, width = work.shape
    for y in range(height):
        left_to_right = y % 2 == 0
        xs = range(width) if left_to_right else range(width - 1, -1, -1)
        direction = 1 if left_to_right else -1
        for x in xs:
            old = work[y, x]
            new = 1.0 if old >= 0.5 else 0.0
            out[y, x] = bool(new)
            err = old - new
            nx = x + direction
            if 0 <= nx < width:
                work[y, nx] += err * 7 / 16
            if y + 1 < height:
                if 0 <= x - direction < width:
                    work[y + 1, x - direction] += err * 3 / 16
                work[y + 1, x] += err * 5 / 16
                if 0 <= nx < width:
                    work[y + 1, nx] += err * 1 / 16
    return out


def portrait_points(theme: str, rng: np.random.Generator) -> np.ndarray:
    """Return sampled x/y banner coordinates from a 300x340 dither grid."""
    source = Image.open(SOURCE).convert("RGBA")
    crop = ImageOps.fit(
        source,
        (300, 340),
        method=Image.Resampling.LANCZOS,
        centering=(0.56, 0.42),
    )
    rgb = crop.convert("RGB")
    alpha = np.asarray(crop.getchannel("A"), dtype=np.float32) / 255.0

    if theme == "dark":
        lum = np.asarray(ImageOps.grayscale(rgb), dtype=np.float32)
        yy, xx = np.mgrid[0:340, 0:300].astype(np.float32)
        dist = np.sqrt(((xx - 154) / 138.0) ** 2 + ((yy - 168) / 162.0) ** 2)
        vignette = np.clip(1.22 - dist, 0.0, 1.0) ** 0.85
        prepared = Image.fromarray(np.uint8(np.clip(lum * alpha * vignette, 0, 255)), "L")
        prepared = ImageOps.autocontrast(prepared, cutoff=2)
        select_lit = True
    else:
        white = Image.new("RGBA", crop.size, "white")
        white.alpha_composite(crop)
        prepared = ImageOps.autocontrast(ImageOps.grayscale(white.convert("RGB")), cutoff=1)
        select_lit = False

    prepared = ImageEnhance.Contrast(prepared).enhance(1.32)
    prepared = prepared.filter(ImageFilter.UnsharpMask(radius=2, percent=160, threshold=1))
    bits = floyd_steinberg(np.asarray(prepared))
    active = bits if select_lit else ~bits
    if theme == "dark":
        active &= alpha > 0.08

    ys, xs = np.where(active)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    points = np.column_stack((74 + xs, 154 + ys)).astype(np.float32)
    if len(points) > 28000:
        points = points[rng.choice(len(points), 28000, replace=False)]
    return points


def sample_logo_points(
    image: Image.Image, rng: np.random.Generator, count: int
) -> np.ndarray:
    """Sample a silhouette into the visual frame's coordinate space."""
    alpha = np.asarray(image.getchannel("A"))
    ys, xs = np.where(alpha > 127)
    chosen = rng.choice(len(xs), count, replace=len(xs) < count)
    return np.column_stack((89 + xs[chosen] * 0.675, 188 + ys[chosen] * 0.675)).astype(
        np.float32
    )


def transport(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Order target points by minimum-cost assignment from source points."""
    rows, cols = linear_sum_assignment(cdist(source, target, metric="sqeuclidean"))
    ordered = np.empty_like(target)
    ordered[rows] = target[cols]
    return ordered


def num(value: float) -> str:
    return f"{value:.1f}".rstrip("0").rstrip(".")


def point_path(points: np.ndarray) -> str:
    """Aggregate adjacent horizontal one-pixel dots into compact SVG path runs."""
    if not len(points):
        return ""
    integer = np.rint(points).astype(int)
    unique = sorted({(int(x), int(y)) for x, y in integer}, key=lambda p: (p[1], p[0]))
    chunks: list[str] = []
    i = 0
    while i < len(unique):
        x0, y = unique[i]
        x1 = x0
        i += 1
        while i < len(unique) and unique[i][1] == y and unique[i][0] <= x1 + 1:
            x1 = unique[i][0]
            i += 1
        chunks.append(f"M{x0} {y}h{x1 - x0 + 1}")
    return "".join(chunks)


def dotted_leader(x1: float, x2: float, y: float) -> str:
    if x2 <= x1:
        return ""
    return "".join(f"M{x} {num(y)}h1" for x in np.arange(x1, x2, 5.0))


def text_width(text: str, font_size: float) -> float:
    """Stable monospace width used both for textLength and leader placement."""
    return len(text) * font_size * 0.605


def animate_values(points: list[np.ndarray], index: int) -> str:
    return ";".join(f"{num(p[index, 0])} {num(p[index, 1])}" for p in points)


def render_svg(
    theme_name: str,
    portrait: np.ndarray,
    logo_points: dict[str, np.ndarray],
    rng: np.random.Generator,
) -> str:
    t = THEMES[theme_name]
    n = min(TRAVELLER_COUNT, len(portrait))
    source = portrait[rng.choice(len(portrait), n, replace=False)]
    satellite = transport(source, logo_points["satellite"][:n])
    vision = transport(satellite, logo_points["vision"][:n])
    code = transport(vision, logo_points["code"][:n])

    times = [0, 3.0, 4.3, 6.3, 7.6, 9.6, 10.9, 12.9, 14.2]
    key_times = ";".join(num(v / LOOP_SECONDS) for v in times)
    frames = [source, source, satellite, satellite, vision, vision, code, code, source]
    opacity_values = "0;0;1;1;1;1;1;1;0"

    parts: list[str] = [
        '<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" '
        'aria-labelledby="title desc">',
        '<title id="title">Somesh\'s live system profile</title>',
        '<desc id="desc">Animated terminal profile with a dithered portrait '
        "and satellite, computer vision, and code silhouettes.</desc>",
        "<defs>",
        '<filter id="shadow" x="-20%" y="-20%" width="140%" height="150%">'
        f'<feDropShadow dx="0" dy="12" stdDeviation="16" flood-color="{t["shadow"]}" '
        'flood-opacity=".28"/></filter>',
        '<filter id="glow" x="-100%" y="-100%" width="300%" height="300%">'
        f'<feGaussianBlur stdDeviation="3" result="b"/><feFlood flood-color="{t["chrome"]}" '
        'flood-opacity=".35"/><feComposite in2="b" operator="in"/>'
        '<feMerge><feMergeNode/><feMergeNode in="SourceGraphic"/></feMerge></filter>',
        '<clipPath id="visualClip"><rect x="49" y="124" width="390" height="414" rx="3"/></clipPath>',
        "</defs>",
        f'<rect width="{W}" height="{H}" rx="18" fill="{t["bg"]}"/>',
        f'<rect x="13" y="13" width="1154" height="584" rx="13" fill="{t["panel"]}" '
        f'stroke="{t["line"]}" filter="url(#shadow)"/>',
        f'<path d="M13 62H1167" stroke="{t["line"]}"/>',
        '<circle cx="38" cy="38" r="6" fill="#FF5F57"/>'
        '<circle cx="59" cy="38" r="6" fill="#FEBC2E"/>'
        '<circle cx="80" cy="38" r="6" fill="#28C840"/>',
        f'<text x="590" y="43" text-anchor="middle" fill="{t["muted"]}" '
        'font-family="ui-monospace,SFMono-Regular,Consolas,monospace" font-size="13" '
        'letter-spacing=".4">profile.sh --live</text>',
        f'<rect x="35" y="88" width="418" height="472" rx="6" fill="{t["panel2"]}" '
        f'stroke="{t["line"]}"/>',
        f'<path d="M35 124H453" stroke="{t["line"]}"/>',
        f'<text x="49" y="111" fill="{t["chrome"]}" '
        'font-family="ui-monospace,SFMono-Regular,Consolas,monospace" font-size="13" '
        'font-weight="700" letter-spacing="1.2">VISUAL.MAP</text>',
        f'<text x="438" y="111" text-anchor="end" fill="{t["muted"]}" '
        'font-family="ui-monospace,SFMono-Regular,Consolas,monospace" font-size="11">300×340 / 1-BIT</text>',
        f'<path d="M49 141h12M49 141v12M439 141h-12M439 141v12M49 539h12M49 539v-12'
        f'M439 539h-12M439 539v-12" fill="none" stroke="{t["chrome"]}" opacity=".55"/>',
        '<g clip-path="url(#visualClip)" shape-rendering="crispEdges">',
        '<g opacity="1">',
    ]

    sat_centroid = satellite.mean(axis=0)
    band_ids = rng.integers(0, 94, size=len(portrait))
    noise = rng.normal(0, 4, size=(94, 2))
    for band in range(94):
        pts = portrait[band_ids == band]
        if not len(pts):
            continue
        centroid = pts.mean(axis=0)
        delta = (sat_centroid - centroid) * 0.18 + noise[band]
        d = point_path(pts)
        parts.append(
            f'<path d="{d}" fill="none" stroke="{t["portrait"]}" stroke-width="1" '
            'opacity=".94">'
            f'<animateTransform attributeName="transform" type="translate" begin="{INTRO_SECONDS}s" '
            f'dur="{LOOP_SECONDS}s" repeatCount="indefinite" calcMode="linear" '
            f'keyTimes="{key_times}" values="0 0;0 0;{num(delta[0])} {num(delta[1])};'
            f'{num(delta[0])} {num(delta[1])};0 0;0 0;0 0;0 0;0 0"/>'
            f'<animate attributeName="opacity" begin="{INTRO_SECONDS}s" dur="{LOOP_SECONDS}s" '
            f'repeatCount="indefinite" keyTimes="{key_times}" '
            'values=".94;.94;0;0;0;0;0;0;.94"/></path>'
        )

    for i in range(n):
        positions = animate_values(frames, i)
        parts.append(
            f'<path d="M-.65-.65h1.3v1.3h-1.3z" fill="{t["portrait"]}">'
            f'<animateTransform attributeName="transform" type="translate" begin="{INTRO_SECONDS}s" '
            f'dur="{LOOP_SECONDS}s" repeatCount="indefinite" calcMode="linear" '
            f'keyTimes="{key_times}" values="{positions}"/>'
            f'<animate attributeName="opacity" begin="{INTRO_SECONDS}s" dur="{LOOP_SECONDS}s" '
            f'repeatCount="indefinite" calcMode="linear" keyTimes="{key_times}" '
            f'values="{opacity_values}"/></path>'
        )
    parts.append("</g>")

    intro_ids = rng.integers(0, 60, size=len(portrait))
    order = rng.permutation(60)
    starts = np.empty(60)
    starts[order] = np.linspace(0.05, 1.2, 60)
    for group in range(60):
        pts = portrait[intro_ids == group]
        if not len(pts):
            continue
        parts.append(
            f'<path d="{point_path(pts)}" fill="none" stroke="{t["portrait"]}" '
            'stroke-width="1" opacity="0">'
            f'<animate attributeName="opacity" begin="{num(starts[group])}s" dur=".8s" '
            'values="0;1" fill="freeze"/>'
            '<animate attributeName="opacity" begin="3.08s" dur=".12s" values="1;0" fill="freeze"/>'
            "</path>"
        )
    parts.extend(
        [
            "</g>",
            f'<text x="58" y="551" fill="{t["muted"]}" '
            'font-family="ui-monospace,SFMono-Regular,Consolas,monospace" font-size="10">'
            f'PTS {len(portrait):05d} · FS/SERPENTINE</text>',
            f'<rect x="474" y="88" width="672" height="472" rx="6" fill="{t["panel2"]}" '
            f'stroke="{t["line"]}"/>',
            f'<path d="M474 124H1146" stroke="{t["line"]}"/>',
            f'<text x="490" y="111" fill="{t["chrome"]}" '
            'font-family="ui-monospace,SFMono-Regular,Consolas,monospace" font-size="13" '
            'font-weight="700" letter-spacing="1.2">SYSTEM.INFO</text>',
            '<g filter="url(#glow)"><circle cx="888" cy="106" r="4" fill="#FF4D5A">'
            '<animate attributeName="opacity" values="1;.3;1" dur="1.6s" repeatCount="indefinite"/>'
            '</circle></g>',
            '<text x="900" y="111" fill="#FF4D5A" '
            'font-family="ui-monospace,SFMono-Regular,Consolas,monospace" font-size="12" '
            'font-weight="700">LIVE</text>',
            f'<rect x="954" y="94" width="174" height="24" rx="12" fill="{t["chrome"]}" opacity=".16" '
            f'stroke="{t["chrome"]}"/>',
            f'<text x="1041" y="111" text-anchor="middle" fill="{t["chrome"]}" '
            'font-family="ui-monospace,SFMono-Regular,Consolas,monospace" font-size="14" '
            'font-weight="700">@Somesh04-tech</text>',
        ]
    )

    value_right = 1127.0
    row_y = 153.0
    for label, value in ROWS:
        value_len = text_width(value, 14)
        label_len = text_width(label, 14)
        leader_start = 491 + label_len + 12
        leader_end = value_right - value_len - 12
        parts.extend(
            [
                f'<text x="491" y="{num(row_y)}" fill="{t["muted"]}" '
                'font-family="ui-monospace,SFMono-Regular,Consolas,monospace" font-size="14">'
                f"{html.escape(label)}</text>",
                f'<path d="{dotted_leader(leader_start, leader_end, row_y - 4)}" '
                f'fill="none" stroke="{t["line"]}" stroke-width="1" shape-rendering="crispEdges"/>',
                f'<text x="{num(value_right)}" y="{num(row_y)}" text-anchor="end" '
                f'fill="{t["text"]}" font-family="ui-monospace,SFMono-Regular,Consolas,monospace" '
                f'font-size="14" textLength="{num(value_len)}" lengthAdjust="spacingAndGlyphs">'
                f"{html.escape(value)}</text>",
            ]
        )
        row_y += 23

    parts.extend(
        [
            f'<path d="M490 530H1130" stroke="{t["line"]}"/>',
            f'<text x="491" y="548" fill="{t["accent"]}" '
            'font-family="ui-monospace,SFMono-Regular,Consolas,monospace" font-size="11">'
            "● ALL SYSTEMS NOMINAL</text>",
            f'<text x="1128" y="548" text-anchor="end" fill="{t["muted"]}" '
            'font-family="ui-monospace,SFMono-Regular,Consolas,monospace" font-size="11">'
            "UTC+5:30 · IN NODE</text>",
            "</svg>",
        ]
    )
    return "".join(parts)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    if not SOURCE.exists():
        make_source_emblem()
    logos = make_logos()

    portraits: dict[str, np.ndarray] = {}
    for index, theme in enumerate(THEMES):
        rng = np.random.default_rng(SEED + index)
        points = portrait_points(theme, rng)
        portraits[theme] = points
        np.save(DATA / f"portrait-{theme}.npy", points)

    for index, theme in enumerate(THEMES):
        rng = np.random.default_rng(SEED + 100 + index)
        sampled = {
            name: sample_logo_points(image, rng, TRAVELLER_COUNT)
            for name, image in logos.items()
        }
        for name, points in sampled.items():
            np.save(DATA / f"{name}-{theme}.npy", points)
        svg = render_svg(theme, portraits[theme], sampled, rng)
        output = ASSETS / f"banner-{theme}.v1.svg"
        output.write_text(svg, encoding="utf-8")
        byte_size = output.stat().st_size
        print(
            f"{output.relative_to(ROOT)}: {byte_size:,} bytes "
            f"({byte_size / 1024:.1f} KiB), {len(portraits[theme]):,} portrait dots, "
            f"{TRAVELLER_COUNT} travellers"
        )


if __name__ == "__main__":
    main()
