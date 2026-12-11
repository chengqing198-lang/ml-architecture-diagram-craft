"""Reusable 3D isometric + 2D iconographic Matplotlib primitives for ML/DL architecture plates.

Implements the AlphaEarth-inspired 1:1 ISO A4 (159.20 mm) visual grammar:
- Physical point coordinate canvas (top-left origin) with TrueType vector typography (pdf.fonttype = 42)
- 3D isometric tensor prisms, tri-color latent cubes, non-negative cones, wireframe uncertainty spheres
- Solid dark trapezoid encoder/decoder funnels, rounded pills, crisp orthogonal arrows
- Minimal 2D operator glyphs (residual skip, attention, Gaussian bell, coupled tree, dilated grid, Fourier wave)
- Authentic percentile-stretched remote-sensing / scientific array tile helper with neutral missing-data tint
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
mpl.rcParams.update({
    "pdf.fonttype": 42,
    "pdf.compression": 8,
    "image.composite_image": False,
    "savefig.facecolor": "white",
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "path.simplify": False,
})

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon
from matplotlib.textpath import TextToPath

PT_PER_MM = 72.0 / 25.4
A4_WIDTH_MM = 159.20
A4_WIDTH_PT = A4_WIDTH_MM * PT_PER_MM

INK = "#162322"
GRAY = "#455555"
LINE = "#7B8A88"
EMPTY_TILE_RGB = np.array([238, 242, 245], dtype=np.uint8)

PASTEL_ZONES = {
    "A": ("#EFF4FA", "#AFC5DA"),
    "B": ("#EEF7F2", "#ACD0BC"),
    "C": ("#FDF7EA", "#DCC99E"),
    "D": ("#F4EFFA", "#C4B5D8"),
    "E": ("#EDF5F6", "#AAC9CA"),
}


def resolve_tnr_fonts() -> dict[tuple[bool, bool], FontProperties]:
    """Resolve genuine Times New Roman TrueType faces with cross-platform serif fallback."""
    win_fonts = Path(r"C:\Windows\Fonts")
    candidates = {
        (False, False): ["times.ttf", "Times.ttf", "LiberationSerif-Regular.ttf"],
        (True, False): ["timesbd.ttf", "Timesbd.ttf", "LiberationSerif-Bold.ttf"],
        (False, True): ["timesi.ttf", "Timesi.ttf", "LiberationSerif-Italic.ttf"],
        (True, True): ["timesbi.ttf", "Timesbi.ttf", "LiberationSerif-BoldItalic.ttf"],
    }
    fonts = {}
    for key, names in candidates.items():
        found = next((win_fonts / nm for nm in names if (win_fonts / nm).exists()), None)
        if found is not None:
            fonts[key] = FontProperties(fname=str(found))
        else:
            bold, italic = key
            fonts[key] = FontProperties(
                family="serif",
                weight="bold" if bold else "normal",
                style="italic" if italic else "normal",
            )
    return fonts

PALETTES = {
    "A": {
        "name": "AlphaEarth Canonical Matte",
        "accents": ["#7C9AB8", "#9D8BB8", "#7EAA8A", "#C98A8A"],
        "cube": ["#DB635D", "#EDC954", "#438F9B"],
        "enclosure": "#F2F4F6",
        "readout_bg": "#FCFCFB",
        "lowercase_tags": False,
    },
    "B": {
        "name": "Nature Editorial Teal & Terracotta",
        "accents": ["#3B6E9C", "#C45A3B", "#1B6B63", "#C8923B"],
        "cube": ["#C66B4C", "#E7B55E", "#27786F"],
        "enclosure": "#F2F4F6",
        "readout_bg": "#FCFCFB",
        "lowercase_tags": True,
    },
    "C": {
        "name": "Full-Width Hero Editorial",
        "accents": ["#518B96", "#B18D60", "#538576", "#A96A66"],
        "cube": ["#CF795A", "#EBC477", "#428783"],
        "enclosure": "#F2F4F6",
        "readout_bg": "#FCFCFB",
        "lowercase_tags": False,
    },
}


def mix(color: str | tuple, other: str | tuple = "white", ratio: float = 0.5) -> tuple[float, float, float]:
    """Linearly blend two RGB colors."""
    c1 = np.array(to_rgb(color), dtype=float)
    c2 = np.array(to_rgb(other), dtype=float)
    out = c1 * (1.0 - ratio) + c2 * ratio
    return (float(out[0]), float(out[1]), float(out[2]))


def stretch_percentiles(arr: np.ndarray, lo: float = 2.0, hi: float = 98.0) -> np.ndarray:
    """Linear percentile stretch to [0, 1], preserving NaNs."""
    arr = np.asarray(arr, dtype=float)
    p_lo, p_hi = np.nanpercentile(arr, [lo, hi])
    span = max(float(p_hi - p_lo), 1e-12)
    return np.clip((arr - p_lo) / span, 0.0, 1.0)


def colorize_array(
    arr: np.ndarray,
    hex_stops: Sequence[str],
    empty_rgb: np.ndarray = EMPTY_TILE_RGB,
) -> np.ndarray:
    """Map a normalized [0, 1] 2D array to uint8 RGB with explicit missing-coverage neutral tint."""
    arr = np.asarray(arr, dtype=float)
    stops = np.array([to_rgb(c) for c in hex_stops], dtype=float)
    grid = np.linspace(0.0, 1.0, len(stops))
    clean = np.nan_to_num(arr, nan=0.0)
    rgb = np.stack([np.interp(clean, grid, ch) for ch in stops.T], axis=-1)
    out = np.round(255.0 * rgb).astype(np.uint8)
    out[~np.isfinite(arr)] = empty_rgb
    return out


class IsoPlate:
    """Exact-point 1:1 A4 publication canvas for 3D+2D ML/DL architecture diagrams."""

    def __init__(
        self,
        height_pt: float = 394.0,
        width_pt: float = A4_WIDTH_PT,
        palette: str = "A",
        min_font_pt: float = 7.5,
    ) -> None:
        if palette not in PALETTES:
            raise ValueError(f"Unknown palette {palette!r}; choose from {sorted(PALETTES)}")
        self.w = float(width_pt)
        self.h = float(height_pt)
        self.palette_key = palette
        self.pal = PALETTES[palette]
        self.c = list(self.pal["accents"])
        self.min_font_pt = float(min_font_pt)

        self.fig = plt.figure(figsize=(self.w / 72.0, self.h / 72.0), facecolor="white")
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0], xlim=(0.0, self.w), ylim=(self.h, 0.0), aspect="auto")
        self.ax.axis("off")
        self.labels: list[str] = []
        self.fonts = resolve_tnr_fonts()

    def text(
        self,
        x: float,
        y: float,
        s: str,
        size: float = 8.5,
        bold: bool = False,
        italic: bool = False,
        ha: str = "center",
        va: str = "center",
        color: str | tuple = INK,
        rot: float = 0.0,
    ) -> None:
        sz = max(float(size), self.min_font_pt)
        self.ax.text(
            x,
            y,
            s,
            ha=ha,
            va=va,
            fontsize=sz,
            fontproperties=self.fonts[(bold, italic)],
            color=color,
            rotation=rot,
            zorder=9,
            clip_on=False,
        )
        self.labels.append(s)

    def draw_rich_line(
        self,
        x: float,
        y: float,
        parts: Sequence[tuple[str, float, bool, bool, float, str | tuple]],
        ha: str = "left",
        gap: float = 1.0,
    ) -> None:
        """Render mixed upright/italic/bold/subscript Times New Roman spans with zero overlap."""
        widths = []
        for s, sz, bold, italic, _, _ in parts:
            fp = self.fonts[(bold, italic)].copy()
            fp.set_size(sz)
            widths.append(TextToPath().get_text_width_height_descent(s, fp, False)[0])
        total = sum(widths) + gap * max(len(parts) - 1, 0)
        cur = x if ha == "left" else (x - total / 2.0 if ha == "center" else x - total)
        for (s, sz, bold, italic, dy, col), w in zip(parts, widths):
            self.text(cur, y + dy, s, size=sz, bold=bold, italic=italic, ha="left", color=col)
            cur += w + gap

    def zone(
        self,
        key: str,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        fill: str | None = None,
        edge: str | None = None,
    ) -> None:
        """Draw a CCF-A soft pastel rounded dashed module enclosure with integrated header."""
        dfill, dedge = PASTEL_ZONES.get(key.upper(), ("#F2F4F6", "#B5C8DC"))
        self.box(x, y, w, h, fill=fill or dfill, edge=edge or dedge, r=6.5, lw=0.85, ls=(0, (3.0, 2.0)), z=1.2)
        tag = key.lower() if self.pal["lowercase_tags"] else key.upper()
        self.text(x + 6.5, y + 9.5, tag, size=11.2, bold=True, ha="left", color=INK)
        self.text(x + 18.5, y + 9.8, title, size=9.5, bold=True, ha="left", color=INK)

    def chip(
        self,
        cx: float,
        cy: float,
        w: float,
        h: float,
        label: str,
        color: str | tuple,
        size: float = 7.6,
        bold: bool = False,
        italic: bool = False,
    ) -> None:
        """Draw a compact sub-operator chip inside a parallel pathway row."""
        self.box(cx - w / 2.0, cy - h / 2.0, w, h, mix(color, "white", 0.84), mix(color, INK, 0.25), r=2.5, lw=0.65, z=4.5)
        self.text(cx, cy, label, size=size, bold=bold, italic=italic, color=INK)

    def line(
        self,
        pts: Sequence[tuple[float, float]],
        color: str | tuple = INK,
        lw: float = 0.7,
        ls: str | tuple = "-",
        z: float = 3.0,
    ) -> None:
        xs, ys = zip(*pts)
        self.ax.plot(
            xs,
            ys,
            color=color,
            lw=lw,
            ls=ls,
            solid_capstyle="round",
            dash_capstyle="round",
            solid_joinstyle="round",
            zorder=z,
        )

    def poly(
        self,
        pts: Sequence[tuple[float, float]],
        fill: str | tuple,
        edge: str | tuple = INK,
        lw: float = 0.6,
        z: float = 4.0,
    ) -> None:
        self.ax.add_patch(Polygon(pts, closed=True, facecolor=fill, edgecolor=edge, lw=lw, zorder=z))

    def box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str | tuple = "white",
        edge: str | tuple = "none",
        r: float = 0.0,
        lw: float = 0.65,
        ls: str | tuple = "-",
        z: float = 2.0,
    ) -> None:
        self.ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={r}",
                facecolor=fill,
                edgecolor=edge,
                lw=lw,
                linestyle=ls,
                zorder=z,
            )
        )

    def pill(
        self,
        cx: float,
        cy: float,
        w: float,
        h: float,
        color: str | tuple,
        lines: Sequence[str],
        size: float = 8.15,
        tint: float = 0.87,
    ) -> None:
        self.box(cx - w / 2.0, cy - h / 2.0, w, h, mix(color, "white", tint), "none", r=h / 2.0, z=2.5)
        n = len(lines)
        for idx, line_txt in enumerate(lines):
            dy = (idx - (n - 1) / 2.0) * (size * 1.15)
            self.text(cx, cy + dy, line_txt, size=size, bold=True)

    def dot(
        self,
        x: float,
        y: float,
        r: float,
        fill: str | tuple,
        edge: str | tuple = "none",
        lw: float = 0.7,
        z: float = 5.0,
    ) -> None:
        self.ax.add_patch(Circle((x, y), r, facecolor=fill, edgecolor=edge, lw=lw, zorder=z))

    def arrow(
        self,
        pts: Sequence[tuple[float, float]],
        color: str | tuple = INK,
        lw: float = 0.72,
        dashed: bool = False,
        head: float = 2.8,
    ) -> None:
        self.line(pts, color=color, lw=lw, ls=(0, (2, 2)) if dashed else "-")
        a, b = np.array(pts[-2], dtype=float), np.array(pts[-1], dtype=float)
        vec = b - a
        norm = float(np.linalg.norm(vec))
        if norm < 1e-9:
            return
        d = vec / norm
        n = np.array([-d[1], d[0]])
        self.poly(
            [tuple(b), tuple(b - d * head + n * head * 0.52), tuple(b - d * head - n * head * 0.52)],
            fill=color,
            edge=color,
            lw=0.2,
            z=3.5,
        )

    def prism(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        d: float,
        color: str | tuple,
        stack: bool = False,
        slices: int = 0,
    ) -> None:
        """Draw a balanced 3D isometric rectangular prism with optional multi-channel slices."""
        if stack:
            for k in (2, 1):
                self.prism(x + 2.1 * k, y - 1.3 * k, w, h, d, mix(color, "white", 0.13 * k), stack=False)
        top = mix(color, "white", 0.36)
        side = mix(color, INK, 0.25)
        dy = -d * 0.62
        self.poly([(x, y), (x + d, y + dy), (x + w + d, y + dy), (x + w, y)], top)
        self.poly([(x + w, y), (x + w + d, y + dy), (x + w + d, y + h + dy), (x + w, y + h)], side)
        self.poly([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], color)
        if slices > 1:
            seam = mix(color, INK, 0.45)
            for k in range(1, slices):
                sx = x + w * (k / slices)
                self.line([(sx, y), (sx, y + h)], color=seam, lw=0.42, z=4.5)
                self.line([(sx, y), (sx + d, y + dy)], color=seam, lw=0.42, z=4.5)

    def cube(
        self,
        x: float,
        y: float,
        w: float = 13.0,
        h: float = 15.0,
        d: float = 7.0,
        colors: Sequence[str] | None = None,
    ) -> None:
        """Draw a tri-color 3D isometric bottleneck / embedding cube."""
        face, top, side = list(colors) if colors is not None else self.pal["cube"]
        dy = -d * 0.67
        self.poly([(x, y), (x + d, y + dy), (x + w + d, y + dy), (x + w, y)], top)
        self.poly([(x + w, y), (x + w + d, y + dy), (x + w + d, y + h + dy), (x + w, y + h)], side)
        self.poly([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], face)

    def cone(
        self,
        cx: float,
        base_y: float,
        width: float = 14.0,
        height: float = 16.0,
        color: str | tuple | None = None,
    ) -> None:
        """Draw a 3D matte cone (e.g. non-negative softplus / exponential activation)."""
        c = color or self.c[2]
        hw = width / 2.0
        self.poly([(cx - hw, base_y), (cx, base_y - height), (cx + hw, base_y)], mix(c, "white", 0.32), c, lw=0.6, z=4.5)
        self.ax.add_patch(Ellipse((cx, base_y), width, width * 0.285, facecolor=c, edgecolor=INK, lw=0.5, zorder=5))

    def sphere(self, cx: float, cy: float, r: float, color: str | tuple | None = None) -> None:
        """Draw a wireframe probability / uncertainty sphere."""
        c = color or self.c[1]
        self.dot(cx, cy, r, mix(c, "white", 0.82), c, lw=0.6, z=5.0)
        for wr in (0.6, 1.3):
            self.ax.add_patch(Ellipse((cx, cy), wr * r, 2.0 * r, facecolor="none", edgecolor=c, lw=0.42, zorder=6))
        for dy in (-0.45, 0.0, 0.45):
            self.ax.add_patch(
                Ellipse(
                    (cx, cy + dy * r),
                    2.0 * r * np.sqrt(1.0 - dy * dy),
                    0.24 * r,
                    facecolor="none",
                    edgecolor=c,
                    lw=0.4,
                    zorder=6,
                )
            )

    def funnel(
        self,
        x: float,
        y: float,
        encoder: bool = True,
        label: str = "E",
        fill: str = "#22302F",
    ) -> None:
        """Draw a solid trapezoid encoder (wide->narrow) or decoder (narrow->wide)."""
        a, b = (11.0, 6.0) if encoder else (6.0, 11.0)
        self.poly([(x, y - a), (x + 13.0, y - b), (x + 13.0, y + b), (x, y + a)], fill)
        self.text(x + 6.5, y, label, size=8.0, bold=True, color="white")

    def panel_header(self, x: float, y: float, tag: str, title: str, lowercase: bool | None = None) -> None:
        use_lower = self.pal["lowercase_tags"] if lowercase is None else lowercase
        self.text(x, y, tag.lower() if use_lower else tag.upper(), size=11.7, bold=True, ha="left", color=INK)
        self.text(x + 16.0, y + 0.2, title, size=9.0, bold=True, ha="left", color=INK)

    def tile(self, rgb_uint8: np.ndarray, cx: float, cy: float, size: float) -> None:
        """Place a framed square authentic data thumbnail centered at (cx, cy)."""
        self.ax.imshow(
            np.asarray(rgb_uint8, dtype=np.uint8),
            extent=[cx - size / 2.0, cx + size / 2.0, cy + size / 2.0, cy - size / 2.0],
            interpolation="none",
            aspect="auto",
            zorder=4,
            resample=False,
        )
        self.box(cx - size / 2.0, cy - size / 2.0, size, size, fill="none", edge=INK, r=0.0, lw=0.65, z=5.0)

    def glyph(self, kind: str, x: float, y: float, scale: float = 1.0, color: str | tuple | None = None) -> None:
        """Draw a compact 2D mathematical / neural operator glyph."""
        c = color or self.c[0]
        s = float(scale)

        def ln(points: Iterable[tuple[float, float]], col: str | tuple = INK, lw: float = 0.85) -> None:
            self.line([(x + i * s, y + j * s) for i, j in points], color=col, lw=lw, z=5.0)

        if kind == "skip":
            ln([(-9, 1), (9, 1)])
            for i in (-6, 1):
                self.box(x + i * s, y - 2 * s, 4.2 * s, 6 * s, mix(c, "white", 0.55), c, r=0.7, lw=0.65, z=6.0)
            q = np.linspace(0.0, 1.0, 31)
            ln(list(zip(-8.0 + 16.0 * q, -1.0 - 6.0 * np.sin(np.pi * q))), c)
        elif kind == "attn":
            pts = [(-7, 3), (0, -5), (7, 3)]
            ln([pts[0], pts[1], pts[2], pts[0]], c)
            for i, j in pts:
                self.dot(x + i * s, y + j * s, 2.0 * s, "white", c, lw=0.7, z=6.0)
        elif kind == "bell":
            a = np.linspace(-9.0, 9.0, 32)
            ln([(-9, 4), (9, 4)], LINE, 0.5)
            ln(list(zip(a, 4.0 - 10.0 * np.exp(-a * a / 21.0))), c, 1.1)
        elif kind == "tree":
            ln([(-8, 0), (-3, 0), (2, -5), (8, -5)], c)
            ln([(-3, 0), (2, 5), (8, 5)], c)
            for i, j in [(-8, 0), (8, -5), (8, 5)]:
                self.box(x + (i - 1.5) * s, y + (j - 1.5) * s, 3 * s, 3 * s, c, c, r=0.3, lw=0.5, z=6.0)
        elif kind == "grid":
            for i in range(3):
                for j in range(3):
                    fill = c if i == j else mix(c, "white", 0.75)
                    self.box(x + (i * 4 - 6) * s, y + (j * 4 - 6) * s, 3 * s, 3 * s, fill, c, r=0.1, lw=0.4, z=6.0)
        elif kind == "wave":
            a = np.linspace(-9.0, 9.0, 40)
            ln(list(zip(a, 4.0 * np.sin(0.5 * a))), c, 1.0)
        elif kind in ("plus", "mul"):
            self.dot(x, y, 8.5 * s, "white", INK, lw=0.8, z=5.5)
            self.text(x, y, "+" if kind == "plus" else "×", size=10.0 * s, bold=True)
        else:
            raise ValueError(f"Unknown glyph kind: {kind!r}")

    def save_pdf(self, path: str | Path, title: str = "") -> tuple[Path, list[str]]:
        """Save scrubbed TrueType vector PDF and close Matplotlib figure."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(
            out,
            metadata={
                "Title": title or out.stem,
                "Author": None,
                "Creator": None,
                "Producer": None,
                "CreationDate": None,
            },
        )
        plt.close(self.fig)
        return out, list(self.labels)
