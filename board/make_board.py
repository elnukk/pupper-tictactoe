#!/usr/bin/env python3
"""Print the tic-tac-toe board Pupper reads (layout.py describes it).

    python3 board/make_board.py                    # board/board_letter.pdf, US Letter
    python3 board/make_board.py --paper a4         # board/board_a4.pdf
    python3 board/make_board.py --paper tabloid --scale 1.35   # bigger board: Pupper reads it from further
    python3 board/make_board.py --paper custom --scale 1.5     # page sized to the board (poster / plotter)
    python3 board/make_board.py --paper a3 --scale 1.4 --extension   # the extension sheet for the A3 board

The extension is a second sheet (A3, landscape) with three bigger markers, taped
beyond the board's far side, edge to edge with the board's paper (nothing crosses
the grid). Standing over the grid to stamp, Pupper's cameras no longer see the
board's own markers; the extension's are still ahead of them.

Print at 100% ("actual size", never "fit to page"), then measure a corner
square: it must be 4.2 cm (times --scale). Matte paper, and keep the markers
flat and unmarked: the camera finds the board by them. Tape the board down
with the "Pupper's side" line towards the robot.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from reportlab.lib.pagesizes import A3, A4, LETTER, TABLOID, landscape
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas

from layout import EXT_MARKER_CM, EXTENSION_IDS, MARKER_IDS, Layout

HERE = Path(__file__).resolve().parent
PAPERS = {"letter": LETTER, "a4": A4, "tabloid": TABLOID, "a3": A3}


def make(path: Path, layout: Layout, paper: str) -> None:
    w, h = layout.size
    if paper == "custom":  # a page just bigger than the board (poster / plotter)
        page_w, page_h = (w + 2) * cm, (h + 2) * cm
    else:
        page_w, page_h = PAPERS[paper]
    if (w + 0.8) * cm > page_w or (h + 0.8) * cm > page_h:  # printers leave ~4 mm blank at the edges
        raise SystemExit(f"a {w:.1f} x {h:.1f} cm board does not fit on {paper}; "
                         f"use a smaller --scale or --paper custom")
    ox, oy = (page_w - w * cm) / 2, (page_h - h * cm) / 2  # centre the board

    c = canvas.Canvas(str(path), pagesize=(page_w, page_h))
    c.setTitle("Pupper tic-tac-toe board")

    def rect(x, y, rw, rh):  # layout cm, y down -> PDF points, y up
        c.rect(ox + x * cm, page_h - oy - (y + rh) * cm, rw * cm, rh * cm, stroke=0, fill=1)

    c.setFillGray(0)
    for r in layout.grid_lines():
        rect(*r)
    for mid in MARKER_IDS:
        for r in layout.marker_modules(mid):
            rect(*r)

    # Notes between the markers, well away from the grid.
    m = layout.s(layout.marker)
    c.setFillGray(0.35)
    size = 9 * layout.scale
    c.setFont("Helvetica", size)
    top = page_h - oy - m / 2 * cm
    c.drawCentredString(page_w / 2, top, "far side")
    c.setFont("Helvetica-Bold", 1.3 * size)
    bottom = oy + m / 2 * cm
    c.drawCentredString(page_w / 2, bottom + 0.4 * cm * layout.scale, "Pupper's side")
    c.setFont("Helvetica", 0.8 * size)
    c.drawCentredString(page_w / 2, bottom - 0.4 * cm * layout.scale,
                        f"print at 100%: each corner square measures {m:.1f} cm")
    c.showPage()
    c.save()


def make_extension(path: Path, layout: Layout, board_paper: str, paper: str = "a3") -> None:
    """The extension sheet, landscape. Its bottom edge goes against the far edge of the board's
    paper, centred on it: that puts its markers where layout.py says (EXT_NEAR_CM beyond the
    board's far edge)."""
    w, h = layout.size
    bw, bh = (v / cm for v in PAPERS[board_paper])  # the board's paper, cm (portrait)
    ox, oy = (bw - w) / 2, (bh - h) / 2  # the board on its paper: from the paper's side and far edges
    page_w, page_h = landscape(PAPERS[paper])
    pw, ph = page_w / cm, page_h / cm

    def X(x):  # board x -> page cm from the left: the sheet centred on the board
        return x + (pw - w) / 2

    def Y(y):  # board y -> page cm from the bottom: the bottom edge touches the board's paper
        return -oy - y

    top = max(Y(layout.marker_origin(i)[1]) for i in EXTENSION_IDS)
    if top + 1.4 > ph - 0.4:  # one marker module of white above it, and the printer's blank edge
        raise SystemExit(f"the extension's markers don't fit on {paper} with the board on {board_paper}")
    c = canvas.Canvas(str(path), pagesize=(page_w, page_h))
    c.setTitle("Pupper tic-tac-toe board: extension")
    c.setFillGray(0)
    for mid in EXTENSION_IDS:
        for x, y, rw, rh in layout.marker_modules(mid):
            c.rect(X(x) * cm, Y(y + rh) * cm, rw * cm, rh * cm, stroke=0, fill=1)

    # Placing it: the bottom edge against the board paper's far edge, these lines on its sides.
    c.setStrokeGray(0.3)
    c.setLineWidth(1.2)
    c.setFillGray(0.3)
    c.setFont("Helvetica", 10)
    for x, label in ((-ox, "board paper's left edge"), (w + ox, "board paper's right edge")):
        c.line(X(x) * cm, 0.5 * cm, X(x) * cm, 4.0 * cm)
        c.drawCentredString(X(x) * cm, 4.3 * cm, label)
    c.line(X(w / 2) * cm, 0.5 * cm, X(w / 2) * cm, 1.8 * cm)
    c.drawCentredString(X(w / 2) * cm, 2.1 * cm, "board's middle")
    c.setFont("Helvetica-Bold", 13)
    c.drawCentredString(pw / 2 * cm, 6.2 * cm,
                        "this edge  \u25bc  against the far edge of the board's paper, the lines on its sides")
    c.setFont("Helvetica", 10)
    c.drawCentredString(pw / 2 * cm, 5.4 * cm, "keep it flat: tape round its edges, never on or next to the black squares")
    c.setFont("Helvetica-Bold", 12)
    c.drawCentredString(pw / 2 * cm, (ph - 0.9) * cm, "Pupper tic-tac-toe: extension (beyond the board's far side)")
    c.setFont("Helvetica", 10)
    c.drawCentredString(pw / 2 * cm, (ph - 1.5) * cm,
                        f"print at 100%: each black square measures {EXT_MARKER_CM:.1f} cm")
    c.showPage()
    c.save()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper", choices=[*PAPERS, "custom"], default="letter")
    ap.add_argument("--scale", type=float, default=1.0, help="board size, 1 = fits Letter/A4 (cells 5.3 cm)")
    ap.add_argument("--extension", action="store_true",
                    help="the extension sheet (A3, landscape) for the board printed with --paper and --scale")
    ap.add_argument("-o", "--out", type=Path, help="PDF to write (default board/board_<paper>.pdf)")
    args = ap.parse_args()
    layout = Layout(scale=args.scale)
    name = f"board_{args.paper}" + ("" if args.scale == 1.0 else f"_x{args.scale:g}")
    if args.extension:
        out = args.out or HERE / f"extension_{args.paper}" f"{'' if args.scale == 1.0 else f'_x{args.scale:g}'}.pdf"
        make_extension(out, layout, args.paper)
        print(f"wrote {out}: markers {', '.join(map(str, EXTENSION_IDS))}, {EXT_MARKER_CM:.1f} cm, their near sides"
              f" {-layout.marker_origin(EXTENSION_IDS[0])[1] - EXT_MARKER_CM:.1f} cm beyond the board's far edge")
        return
    out = args.out or HERE / f"{name}.pdf"
    make(out, layout, args.paper)
    print(f"wrote {out}: {layout.size[0]:.1f} x {layout.size[1]:.1f} cm board, "
          f"cells {layout.cell:.1f} cm, markers {layout.s(layout.marker):.1f} cm (scale {args.scale:g})")


if __name__ == "__main__":
    main()
