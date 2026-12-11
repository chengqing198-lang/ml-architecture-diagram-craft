"""Standalone PyMuPDF & PNG hygiene auditor for ML/DL architecture diagrams.

Verifies every candidate architecture PDF (and paired 600-DPI RGB PNG) against strict
publication-grade objective technical criteria:
  1. Single page, exact print width (default 159.20 mm +/- 0.10 mm), white outer canvas.
  2. 100% embedded TrueType fonts (pdf.fonttype = 42), minimum font floor (default >= 7.0 pt).
  3. Zero positive-area text-to-text bounding-box overlaps.
  4. Zero edge clipping violations (default >= 3.0 pt margin from all four borders).
  5. Zero text-to-embedded-thumbnail collisions.
  6. Exact expected count of embedded authentic data thumbnails (optional).
  7. Zero blocked internal / tool / scaffolding strings in PDF body text and metadata.
  8. Clean 600-DPI RGB PNG (zero alpha channel, pure white corners, zero text metadata chunks).
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from itertools import combinations
from pathlib import Path

import pymupdf as fitz
from PIL import Image

DEFAULT_BLOCKED = (
    "Codex",
    "Antigravity",
    "OpenAI",
    "Anthropic",
    "Claude",
    "Gemini",
    "Phase 4",
    "Variant A",
    "Variant B",
    "Variant C",
)


def png_chunk_types(path: Path) -> list[str]:
    chunks = []
    with path.open("rb") as fh:
        if fh.read(8) != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Not a valid PNG file: {path}")
        while header := fh.read(8):
            length, kind = struct.unpack(">I4s", header)
            chunks.append(kind.decode("ascii", errors="replace"))
            fh.seek(length + 4, 1)
    return sorted(set(chunks))


def audit_one_pdf(
    pdf_path: Path,
    width_mm: float = 159.20,
    width_tol_mm: float = 0.10,
    max_height_mm: float = 240.0,
    min_font_pt: float = 7.0,
    min_edge_pt: float = 3.0,
    expected_images: int | None = None,
    blocked_words: tuple[str, ...] = DEFAULT_BLOCKED,
    render_png: bool = False,
    png_dpi: int = 600,
) -> dict:
    with fitz.open(pdf_path) as doc:
        page = doc[0]
        w_pt, h_pt = float(page.rect.width), float(page.rect.height)
        w_mm, h_mm = w_pt * 25.4 / 72.0, h_pt * 25.4 / 72.0

        flags = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
        spans = [
            s
            for blk in page.get_text("dict", flags=flags).get("blocks", [])
            for ln in blk.get("lines", [])
            for s in ln.get("spans", [])
            if s.get("text", "").strip()
        ]

        overlaps = []
        for s, t in combinations(spans, 2):
            ix = fitz.Rect(s["bbox"]) & fitz.Rect(t["bbox"])
            if not ix.is_empty:
                overlaps.append({
                    "first": s["text"],
                    "second": t["text"],
                    "intersection_pt": [round(ix.width, 3), round(ix.height, 3)],
                })

        safe_rect = fitz.Rect(min_edge_pt, min_edge_pt, w_pt - min_edge_pt, h_pt - min_edge_pt)
        edge_violations = [s["text"] for s in spans if not safe_rect.contains(fitz.Rect(s["bbox"]))]
        margins_pt = (
            {
                "left": round(min(s["bbox"][0] for s in spans), 2),
                "top": round(min(s["bbox"][1] for s in spans), 2),
                "right": round(w_pt - max(s["bbox"][2] for s in spans), 2),
                "bottom": round(h_pt - max(s["bbox"][3] for s in spans), 2),
            }
            if spans
            else {"left": 0.0, "top": 0.0, "right": 0.0, "bottom": 0.0}
        )

        fonts = page.get_fonts(full=True)
        all_embedded_ttf = bool(fonts) and all(bool(doc.extract_font(f[0])[3]) and f[1] == "ttf" for f in fonts)
        min_sz = min((float(s["size"]) for s in spans), default=0.0)
        max_sz = max((float(s["size"]) for s in spans), default=0.0)

        images = page.get_image_info(xrefs=True)
        image_collisions = [
            s["text"]
            for s in spans
            for im in images
            if not (fitz.Rect(s["bbox"]) & fitz.Rect(im["bbox"])).is_empty
        ]

        meta = dict(doc.metadata or {})
        body = page.get_text("text")
        haystack = (body + "\n" + json.dumps(meta, ensure_ascii=False)).casefold()
        blocked_hits = [w for w in blocked_words if w.casefold() in haystack]

        pix0 = page.get_pixmap(dpi=72, alpha=False, colorspace=fitz.csRGB)
        white_canvas = all(
            pix0.pixel(x, y) == (255, 255, 255)
            for x in (0, pix0.width - 1)
            for y in (0, pix0.height - 1)
        )

        png_path = pdf_path.with_suffix(".png")
        if render_png:
            pix = page.get_pixmap(dpi=png_dpi, alpha=False, colorspace=fitz.csRGB)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            img.save(png_path, format="PNG", dpi=(png_dpi, png_dpi), compress_level=7)

        png_report = None
        png_ok = True
        if png_path.exists():
            chunks = png_chunk_types(png_path)
            with Image.open(png_path) as im:
                sz = im.size
                dpi_val = im.info.get("dpi", (0.0, 0.0))
                white_corners = all(
                    im.getpixel((x, y)) == (255, 255, 255)
                    for x in (0, sz[0] - 1)
                    for y in (0, sz[1] - 1)
                )
                has_text_chunks = bool({"tEXt", "iTXt", "zTXt"} & set(chunks))
                png_ok = (
                    im.mode == "RGB"
                    and white_corners
                    and min(dpi_val) >= png_dpi - 0.5
                    and not has_text_chunks
                )
                png_report = {
                    "path": str(png_path),
                    "mode": im.mode,
                    "pixels": list(sz),
                    "dpi": [round(float(d), 2) for d in dpi_val],
                    "white_corners": white_corners,
                    "chunks": chunks,
                    "pass": png_ok,
                }

        checks = {
            "single_page": len(doc) == 1,
            "width_mm_ok": abs(w_mm - width_mm) <= width_tol_mm,
            "height_mm_ok": 40.0 <= h_mm <= max_height_mm,
            "white_canvas": white_canvas,
            "embedded_truetype_fonts": all_embedded_ttf,
            "min_font_pt_ok": min_sz >= min_font_pt - 1e-3,
            "zero_text_overlaps": len(overlaps) == 0,
            "zero_edge_violations": len(edge_violations) == 0,
            "zero_image_collisions": len(image_collisions) == 0,
            "expected_images_ok": (expected_images is None) or (len(images) == expected_images),
            "zero_blocked_strings": len(blocked_hits) == 0,
            "png_ok": png_ok,
        }

        return {
            "file": pdf_path.name,
            "path": str(pdf_path),
            "pass": all(checks.values()),
            "pages": len(doc),
            "page_mm": [round(w_mm, 3), round(h_mm, 3)],
            "font_min_pt": round(min_sz, 3),
            "font_max_pt": round(max_sz, 3),
            "n_spans": len(spans),
            "n_images": len(images),
            "image_dims_px": [[im["width"], im["height"]] for im in images],
            "margins_pt": margins_pt,
            "overlaps": overlaps[:10],
            "edge_violations": edge_violations[:10],
            "image_collisions": image_collisions[:10],
            "blocked_strings": blocked_hits,
            "metadata": meta,
            "png": png_report,
            "checks": checks,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit 3D+2D ML/DL architecture diagram PDFs and paired 600-DPI PNGs.")
    ap.add_argument("pdfs", nargs="+", help="One or more PDF file paths to audit.")
    ap.add_argument("--width-mm", type=float, default=159.20, help="Exact print width in mm (default: 159.20).")
    ap.add_argument("--width-tol", type=float, default=0.10, help="Allowed width tolerance in mm (default: 0.10).")
    ap.add_argument("--min-font", type=float, default=7.0, help="Minimum legible font size in pt (default: 7.0).")
    ap.add_argument("--min-edge-pt", type=float, default=3.0, help="Minimum page-edge inset in pt (default: 3.0).")
    ap.add_argument("--expected-images", type=int, default=None, help="Exact expected count of embedded thumbnails.")
    ap.add_argument("--render-png", action="store_true", help="Render clean 600-DPI RGB PNG beside each PDF.")
    ap.add_argument("--dpi", type=int, default=600, help="Target PNG DPI (default: 600).")
    ap.add_argument("--out-json", type=str, default=None, help="Optional JSON report output path.")
    args = ap.parse_args(argv)

    results = []
    for raw in args.pdfs:
        p = Path(raw).resolve()
        if not p.exists():
            print(f"[FAIL] File not found: {p}", file=sys.stderr)
            return 2
        res = audit_one_pdf(
            p,
            width_mm=args.width_mm,
            width_tol_mm=args.width_tol,
            min_font_pt=args.min_font,
            min_edge_pt=args.min_edge_pt,
            expected_images=args.expected_images,
            render_png=args.render_png,
            png_dpi=args.dpi,
        )
        results.append(res)
        tag = "PASS" if res["pass"] else "FAIL"
        print(
            f"[{tag}] {res['file']:36s} | {res['page_mm'][0]:.2f}x{res['page_mm'][1]:.2f} mm | "
            f"minPt={res['font_min_pt']:.2f} | img={res['n_images']} | "
            f"ovlp={len(res['overlaps'])} | edge={len(res['edge_violations'])} | "
            f"imgCol={len(res['image_collisions'])} | leaks={len(res['blocked_strings'])}"
        )
        if not res["pass"]:
            failed = {k: v for k, v in res["checks"].items() if not v}
            print(f"       FAILED CHECKS: {failed}")

    all_pass = all(r["pass"] for r in results)
    report = {"all_pass": all_pass, "n_pass": sum(r["pass"] for r in results), "n_total": len(results), "figures": results}
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"SUMMARY: {report['n_pass']}/{report['n_total']} PASS")
    return 0 if all_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
