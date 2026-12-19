#!/usr/bin/env python3
# Dépendance : PyMuPDF.  python -m pip install PyMuPDF
# version Github
"""Découpe un PDF canevas (une page très longue, OneNote) en feuilles A4 horizontales.

En console, le script demande le fichier. `convert_pdf_bytes` découpe un PDF
reçu en mémoire, pour l'interface web.
Il ignore le fond, repère les blocs d'écriture, et les pose les uns sous les
autres. Une seconde passe agrandit chaque page jusqu'à la largeur ou la hauteur.
Aucun passage n'est renvoyé sur une colonne à côté : la lecture reste suivie.
Le fichier produit ne garde pas le vectoriel : chaque page A4 est une image
JPEG à 150 ppp. Le fond de couleur commun, s'il y en a un, est passé en blanc
avant cette mise en image, pour alléger le fichier et garder le trait lisible.
Le dessin des pages utilise plusieurs cœurs du processeur. Si PyTorch voit une
carte CUDA, le nettoyage du fond passe sur cette carte.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError as exc:
    raise ImportError(
        "PyMuPDF manque. Installez-le avec : python -m pip install PyMuPDF"
    ) from exc


class DecoupeError(Exception):
    """Le PDF ne peut pas être découpé."""


# A4 paysage : la largeur utile est le grand côté.
_PORTRAIT_W, _PORTRAIT_H = fitz.paper_size("a4")
PAGE_W = _PORTRAIT_H
PAGE_H = _PORTRAIT_W
MARGIN = 32.0  # ~11 mm
OUTER = 8.0  # air autour d'un bloc, dans le repère du canevas
GLUE = 16.0  # blancs plus petits que ça restent dans le même bloc
HARD_GAP = 8.0
# Un bloc est hors norme s'il s'écarte de plus de 50 % de la largeur habituelle.
# Le zoom suit, dans la même fourchette, puis descend encore s'il le faut pour
# tenir dans la feuille sans ouvrir une deuxième colonne.
ZOOM_SPAN = 0.50
# Moitié du zoom qui remplirait la feuille : plus de trait par page.
DISPLAY_ZOOM = 0.5
# Le PDF final est une image par page. 150 ppp suffit pour relire un cours,
# et la qualité JPEG 80 garde les traits fins sans gonfler les aplats blancs.
RASTER_DPI = 150
JPEG_QUALITY = 80
PAGE_GAP_MAX = 12.0  # blanc maximum entre deux blocs, sur la feuille
# Couleur d'aplat plein page, repérée pendant la lecture. Clé : index de page.
PAPER_FILL: dict[int, tuple[float, float, float]] = {}


@dataclass
class Block:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0


@dataclass
class Piece:
    src_index: int
    clip: fitz.Rect
    scale: float
    kind: str  # norme, large, etroit


@dataclass
class Plan:
    pieces: list[Piece]
    sheets: list[list[Piece]]
    ref_scale: float
    typical_mm: float
    page_mm: tuple[float, float]
    ink_width_mm: tuple[float, float, float]
    ink_height_mm: float
    n_large: int
    n_narrow: int
    n_very_small: int


def usable_size() -> tuple[float, float]:
    return PAGE_W - 2 * MARGIN, PAGE_H - 2 * MARGIN


def pt_to_mm(value: float) -> float:
    return value * 25.4 / 72.0


def format_mm(mm: float) -> str:
    if mm >= 1000:
        text = f"{mm / 1000:.2f} m"
    else:
        text = f"{mm:.0f} mm"
    return text.replace(".", ",")


def format_length(pt: float) -> str:
    return format_mm(pt_to_mm(pt))


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    index = int(round(q * (len(sorted_values) - 1)))
    return sorted_values[max(0, min(len(sorted_values) - 1, index))]


def ask_pdf() -> Path:
    print("PDF à découper (canevas OneNote, une grande page).")
    print("Collez le chemin, puis Entrée. Un chemin vide quitte.")
    while True:
        raw = input("> ").strip().strip('"').strip("'")
        if not raw:
            raise SystemExit(0)
        path = Path(raw)
        if path.is_file() and path.suffix.lower() == ".pdf":
            return path
        print("Ce n'est pas un fichier PDF. Réessayez.")


def is_background(rect: fitz.Rect, page: fitz.Page) -> bool:
    return (
        rect.width > page.rect.width * 0.9
        and rect.height > page.rect.height * 0.9
    )


def collect_vector_ink(page: fitz.Page, page_index: int) -> list[fitz.Rect]:
    rects: list[fitz.Rect] = []
    for drawing in page.get_drawings():
        rect = drawing.get("rect")
        if rect is None or rect.is_empty or rect.is_infinite:
            continue
        if is_background(rect, page):
            fill = drawing.get("fill")
            if page_index not in PAPER_FILL and fill and len(fill) >= 3:
                PAPER_FILL[page_index] = (float(fill[0]), float(fill[1]), float(fill[2]))
            continue
        if rect.width < 0.4 and rect.height < 0.4:
            continue
        rects.append(fitz.Rect(rect))

    for block in page.get_text("blocks"):
        x0, y0, x1, y1, text, _block_no, block_type = block
        rect = fitz.Rect(x0, y0, x1, y1)
        if rect.is_empty or is_background(rect, page):
            continue
        if block_type == 0 and str(text).strip():
            rects.append(rect)
        elif block_type == 1:
            rects.append(rect)
    return rects


def collect_raster_ink(page: fitz.Page, page_index: int) -> list[fitz.Rect]:
    """Repère l'encre d'une page image, par bandes, sans charger tout le canevas."""
    zoom = min(0.15, 480.0 / max(page.rect.width, 1.0))
    strip = 1800.0
    cell_pt = 14.0
    matrix = fitz.Matrix(zoom, zoom)
    rects: list[fitz.Rect] = []
    background: tuple[int, int, int] | None = None
    y = 0.0
    while y < page.rect.height - 0.5:
        clip = fitz.Rect(0, y, page.rect.width, min(page.rect.height, y + strip))
        pix = page.get_pixmap(matrix=matrix, clip=clip, alpha=False, colorspace=fitz.csRGB)
        data = pix.samples
        bg = background
        if bg is None:
            bg = (data[0], data[1], data[2])
            background = bg
            if page_index not in PAPER_FILL:
                PAPER_FILL[page_index] = tuple(channel / 255.0 for channel in bg)
        step = max(1, int(cell_pt * zoom))
        for py in range(0, pix.height, step):
            row = py * pix.width * pix.n
            for px in range(0, pix.width, step):
                i = row + px * pix.n
                if (
                    abs(data[i] - bg[0]) > 22
                    or abs(data[i + 1] - bg[1]) > 22
                    or abs(data[i + 2] - bg[2]) > 22
                ):
                    rx0 = clip.x0 + px / zoom
                    ry0 = clip.y0 + py / zoom
                    rects.append(fitz.Rect(rx0, ry0, rx0 + cell_pt, ry0 + cell_pt))
        y += strip
        done = min(100, int(100 * y / page.rect.height))
        print(f"\r  lecture de l'image {done:3d} %", end="", flush=True)
    print()
    return rects


def collect_ink(page: fitz.Page, page_index: int) -> list[fitz.Rect]:
    rects = collect_vector_ink(page, page_index)
    if len(rects) >= 8:
        return rects
    print("  Peu de traits vectoriels : lecture de l'image de la page.")
    return collect_raster_ink(page, page_index)


def glue_blocks(rects: list[fitz.Rect], gap: float) -> list[Block]:
    """Regroupe les traits séparés par moins de `gap` points."""
    blocks: list[Block] = []
    for rect in sorted(rects, key=lambda item: (item.y0, item.x0)):
        if blocks and rect.y0 <= blocks[-1].y1 + gap:
            last = blocks[-1]
            last.x0 = min(last.x0, rect.x0)
            last.y0 = min(last.y0, rect.y0)
            last.x1 = max(last.x1, rect.x1)
            last.y1 = max(last.y1, rect.y1)
        else:
            blocks.append(Block(rect.x0, rect.y0, rect.x1, rect.y1))
    return blocks


def absorb_specks(blocks: list[Block]) -> list[Block]:
    """Rattache un petit signe isolé au bloc juste au-dessus."""
    if not blocks:
        return []
    kept: list[Block] = [blocks[0]]
    for block in blocks[1:]:
        previous = kept[-1]
        speck = block.height < 18 and block.width < 36
        if speck and 0 <= block.y0 - previous.y1 < 36:
            previous.x0 = min(previous.x0, block.x0)
            previous.x1 = max(previous.x1, block.x1)
            previous.y1 = max(previous.y1, block.y1)
            continue
        kept.append(block)
    return kept


def empty_runs(
    rects: list[fitz.Rect], y0: float, y1: float, min_gap: float
) -> list[tuple[float, float]]:
    step = 3.0
    if y1 <= y0:
        return []
    count = int((y1 - y0) / step) + 2
    occupied = bytearray(count)
    for rect in rects:
        if rect.y1 < y0 or rect.y0 > y1:
            continue
        start = max(0, int((rect.y0 - y0) / step))
        end = min(count - 1, int((rect.y1 - y0) / step))
        for index in range(start, end + 1):
            occupied[index] = 1
    gaps: list[tuple[float, float]] = []
    index = 0
    while index < count:
        if occupied[index]:
            index += 1
            continue
        start = index
        while index < count and not occupied[index]:
            index += 1
        a = y0 + start * step
        b = y0 + index * step
        if b - a >= min_gap:
            gaps.append((a, b))
    return gaps


def hard_spans(start: float, end: float, max_len: float, overlap: float) -> list[tuple[float, float]]:
    spans: list[tuple[float, float]] = []
    cursor = start
    while cursor < end - 0.5:
        cut = min(cursor + max_len, end)
        spans.append((cursor, cut))
        if cut >= end - 0.5:
            break
        cursor = max(cut - overlap, cursor + max_len * 0.55)
    return spans


def split_tall_span(
    rects: list[fitz.Rect],
    y0: float,
    y1: float,
    max_h: float,
    overlap: float,
) -> list[tuple[float, float]]:
    if y1 - y0 <= max_h:
        return [(y0, y1)]
    gaps = empty_runs(rects, y0, y1, HARD_GAP)
    if not gaps:
        return hard_spans(y0, y1, max_h, overlap)

    edges = [y0]
    for gap_start, gap_end in gaps:
        edges.append((gap_start + gap_end) / 2)
    edges.append(y1)
    slices = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
    packed: list[tuple[float, float]] = []
    current: tuple[float, float] | None = None
    for slice_y0, slice_y1 in slices:
        if slice_y1 - slice_y0 > max_h:
            if current is not None:
                packed.append(current)
                current = None
            packed.extend(hard_spans(slice_y0, slice_y1, max_h, overlap))
            continue
        if current is None:
            current = (slice_y0, slice_y1)
            continue
        if slice_y1 - current[0] <= max_h:
            current = (current[0], slice_y1)
        else:
            packed.append(current)
            current = (slice_y0, slice_y1)
    if current is not None:
        packed.append(current)
    return packed


def zoom_for(width: float, typical: float, usable_w: float) -> tuple[float, str]:
    """Un même zoom pour les blocs dans la norme (±50 % de largeur).

    Le plus large d'entre eux remplit la feuille. En dehors de cette bande,
    le zoom baisse pour tenir dans la largeur, ou monte d'au plus 50 %.
    """
    norm_hi = typical * (1.0 + ZOOM_SPAN)
    norm_lo = typical * (1.0 - ZOOM_SPAN)
    ref = usable_w / norm_hi
    if width > norm_hi:
        scale, kind = usable_w / width, "large"
    elif width < norm_lo:
        ceiling = ref * (1.0 + ZOOM_SPAN)
        scale, kind = min(usable_w / max(width, 1.0), ceiling), "etroit"
    else:
        scale, kind = ref, "norme"
    return scale * DISPLAY_ZOOM, kind


def tight_block(rects: list[fitz.Rect], y0: float, y1: float, page: fitz.Rect) -> Block | None:
    inside = [rect for rect in rects if rect.y1 >= y0 and rect.y0 <= y1]
    if not inside:
        return None
    block = Block(
        max(page.x0, min(rect.x0 for rect in inside) - OUTER),
        max(page.y0, min(rect.y0 for rect in inside) - 4),
        min(page.x1, max(rect.x1 for rect in inside) + OUTER),
        min(page.y1, max(rect.y1 for rect in inside) + 4),
    )
    if block.width < 2 or block.height < 2:
        return None
    return block


def page_gap(previous: Piece, current: Piece) -> float:
    source_gap = current.clip.y0 - previous.clip.y1
    if source_gap < 0:
        source_gap = 6.0
    return min(max(source_gap, 3.0) * min(previous.scale, current.scale), PAGE_GAP_MAX)


def sheet_size(pieces: list[Piece]) -> tuple[float, float]:
    """Largeur max et hauteur totale d'une page déjà composée, marges non comprises."""
    width = 0.0
    height = 0.0
    previous: Piece | None = None
    for piece in pieces:
        if previous is not None:
            height += page_gap(previous, piece)
        width = max(width, piece.clip.width * piece.scale)
        height += piece.clip.height * piece.scale
        previous = piece
    return width, height


def fit_sheet(pieces: list[Piece]) -> list[Piece]:
    """Agrandit la page jusqu'à toucher la largeur utile ou la hauteur utile."""
    usable_w, usable_h = usable_size()
    width, height = sheet_size(pieces)
    if width < 1 or height < 1:
        return pieces

    def at(factor: float) -> list[Piece]:
        return [
            Piece(piece.src_index, piece.clip, piece.scale * factor, piece.kind)
            for piece in pieces
        ]

    hi = usable_w / width
    lo = min(hi, 0.05)
    best = min(1.0, hi)
    for _ in range(24):
        mid = (lo + hi) / 2
        _fitted_w, fitted_h = sheet_size(at(mid))
        if fitted_h <= usable_h + 0.4:
            best = mid
            lo = mid
        else:
            hi = mid
    if abs(best - 1.0) < 0.02:
        return pieces
    return at(best)


def pack_sheets(pieces: list[Piece]) -> list[list[Piece]]:
    _usable_w, usable_h = usable_size()
    sheets: list[list[Piece]] = []
    current: list[Piece] = []
    used = 0.0
    for piece in pieces:
        height = piece.clip.height * piece.scale
        gap = page_gap(current[-1], piece) if current else 0.0
        if current and used + gap + height > usable_h + 0.5:
            sheets.append(current)
            current = []
            used = 0.0
            gap = 0.0
        current.append(piece)
        used += gap + height
    if current:
        sheets.append(current)
    return sheets


def build_runs(
    blocks: list[Block], typical: float, usable_w: float
) -> list[tuple[Block, float, str]]:
    """Colle les blocs voisins qui partagent le même zoom, pour une lecture suivie."""
    runs: list[tuple[Block, float, str]] = []
    for block in blocks:
        scale, kind = zoom_for(block.width, typical, usable_w)
        if runs:
            previous, prev_scale, _prev_kind = runs[-1]
            gap = block.y0 - previous.y1
            if -2 <= gap <= 90:
                union = Block(
                    min(previous.x0, block.x0),
                    previous.y0,
                    max(previous.x1, block.x1),
                    max(previous.y1, block.y1),
                )
                union_scale, union_kind = zoom_for(union.width, typical, usable_w)
                close = abs(union_scale - prev_scale) <= max(prev_scale, union_scale) * 0.12
                if close:
                    runs[-1] = (union, union_scale, union_kind)
                    continue
        runs.append((Block(block.x0, block.y0, block.x1, block.y1), scale, kind))
    return runs


def pieces_from_run(
    block: Block,
    scale: float,
    kind: str,
    src_index: int,
    rects: list[fitz.Rect],
    page: fitz.Rect,
    usable_w: float,
    usable_h: float,
) -> list[Piece]:
    overlap = min(48.0, (6.0 * 72.0 / 25.4) / max(scale, 0.15))
    max_src_h = usable_h / max(scale, 0.05)
    spans = (
        [(block.y0, block.y1)]
        if block.height <= max_src_h
        else split_tall_span(rects, block.y0, block.y1, max_src_h, overlap)
    )
    pieces: list[Piece] = []
    for y0, y1 in spans:
        child = tight_block(rects, y0, y1, page)
        if child is None:
            continue
        child_scale = scale
        if child.width * child_scale > usable_w:
            child_scale = usable_w / child.width
        if child.height * child_scale > usable_h:
            child_scale = usable_h / child.height
        pieces.append(
            Piece(
                src_index,
                fitz.Rect(child.x0, child.y0, child.x1, child.y1),
                child_scale,
                kind,
            )
        )
    return pieces


def build_pieces(
    pages: list[tuple[int, list[fitz.Rect], fitz.Rect]],
) -> tuple[list[Piece], float, float]:
    usable_w, usable_h = usable_size()
    prepared: list[tuple[int, list[Block], list[fitz.Rect], fitz.Rect]] = []
    widths: list[float] = []
    for src_index, rects, page_rect in pages:
        blocks = absorb_specks(glue_blocks(rects, GLUE))
        prepared.append((src_index, blocks, rects, page_rect))
        widths.extend(block.width for block in blocks if block.width > 20)
    ordered = sorted(widths) or [usable_w]
    typical = max(percentile(ordered, 0.5), 1.0)
    ref = usable_w / (typical * (1.0 + ZOOM_SPAN)) * DISPLAY_ZOOM

    pieces: list[Piece] = []
    for src_index, blocks, rects, page_rect in prepared:
        for block, scale, kind in build_runs(blocks, typical, usable_w):
            pieces.extend(
                pieces_from_run(
                    block, scale, kind, src_index, rects, page_rect, usable_w, usable_h
                )
            )
    return pieces, typical, ref


def describe(plan: Plan, destination: str) -> None:
    usable_w, usable_h = usable_size()
    min_w, typical_w, max_w = plan.ink_width_mm
    zooms = [piece.scale for sheet in plan.sheets for piece in sheet] or [plan.ref_scale]
    print()
    print(f"Canevas : {format_mm(plan.page_mm[0])} × {format_mm(plan.page_mm[1])}.")
    print(
        "A4 horizontal, utile : "
        f"{pt_to_mm(usable_w):.0f} × {pt_to_mm(usable_h):.0f} mm. Une seule colonne."
    )
    print(
        "Largeur du trait : "
        f"{min_w:.0f} mm au plus étroit, "
        f"{typical_w:.0f} mm en général, "
        f"{max_w:.0f} mm au plus large."
    )
    print(f"Hauteur du trait : {format_mm(plan.ink_height_mm)}.")
    print(
        f"Zoom de départ : {plan.ref_scale * 100:.0f} %. "
        "Les blocs dans la norme le partagent, puis chaque page est agrandie "
        "jusqu'à toucher la largeur ou la hauteur."
    )
    print(
        f"Blocs plus larges : {plan.n_large}. "
        "Leur zoom baisse pour tenir dans la largeur."
    )
    print(
        f"Blocs plus étroits : {plan.n_narrow}. "
        f"Leur zoom monte d'au plus {ZOOM_SPAN * 100:.0f} % par rapport à la norme."
    )
    if plan.n_very_small:
        print(
            f"{plan.n_very_small} bloc(s) très large(s) descendent "
            f"sous {ZOOM_SPAN * 100:.0f} % du zoom de référence, "
            "pour rester sur une seule colonne."
        )
    print(
        "Zooms après recalage : "
        f"de {min(zooms) * 100:.0f} % à {max(zooms) * 100:.0f} %."
    )
    print(f"Découpage : {len(plan.sheets)} page(s). Les coupes suivent les blancs.")
    if PAPER_FILL:
        print("Le fond coloré commun est retiré.")
    print(
        f"Fichier final : une image JPEG par page, {RASTER_DPI} ppp, "
        f"qualité {JPEG_QUALITY}. Le vectoriel n'est pas conservé."
    )
    print(f"Calcul : {compute_label(len(plan.sheets), bool(paper_rgbs()))}.")
    print(f"Fichier prévu : {destination}")


def write_pdf(
    source: fitz.Document,
    sheets: list[list[Piece]],
    destination: Path | None = None,
    title: str | None = None,
) -> bytes:
    usable_w, usable_h = usable_size()
    removed = bleach_paper(source)
    render_from = source
    bleached: fitz.Document | None = None
    if removed:
        print(f"  Fond passé en blanc sur {removed} page(s) du canevas.")
        # La page déjà lue garde l'ancien aplat en cache : on rouvre le flux modifié.
        bleached = fitz.open("pdf", source.tobytes(deflate=True))
        render_from = bleached
    output = fitz.open()
    total = len(sheets)
    for index, sheet in enumerate(sheets, start=1):
        page = output.new_page(width=PAGE_W, height=PAGE_H)
        y = MARGIN
        previous: Piece | None = None
        for piece in sheet:
            if previous is not None:
                y += page_gap(previous, piece)
            dest_w = min(usable_w, piece.clip.width * piece.scale)
            dest_h = min(usable_h - (y - MARGIN), piece.clip.height * piece.scale)
            if dest_w < 1 or dest_h < 1:
                previous = piece
                continue
            dest = fitz.Rect(MARGIN, y, MARGIN + dest_w, y + dest_h)
            page.show_pdf_page(
                dest,
                render_from,
                piece.src_index,
                clip=piece.clip,
                keep_proportion=True,
            )
            y += dest_h
            previous = piece
        footer = fitz.Rect(MARGIN, PAGE_H - MARGIN + 4, PAGE_W - MARGIN, PAGE_H - 6)
        page.insert_textbox(
            footer,
            str(index),
            fontsize=8,
            fontname="helv",
            color=(0.35, 0.35, 0.35),
            align=fitz.TEXT_ALIGN_CENTER,
        )
        print(f"\r  mise en page {index}/{total}", end="", flush=True)
    print()
    pdf = rasterize(
        output,
        destination,
        title=title or (destination.stem if destination is not None else "A4"),
    )
    output.close()
    if bleached is not None:
        bleached.close()
    return pdf


_FILL_COLOR = re.compile(
    rb"([0-9]*\.?[0-9]+)\s+([0-9]*\.?[0-9]+)\s+([0-9]*\.?[0-9]+)\s+(sc|scn|rg|RG)\b"
)


def bleach_paper(document: fitz.Document) -> int:
    """Remplace l'aplat de fond par du blanc, dans le canevas ouvert en mémoire."""
    removed = 0
    for index, fill in PAPER_FILL.items():
        page = document[index]
        if _bleach_page(document, page, fill):
            removed += 1
    return removed


def _bleach_page(
    document: fitz.Document,
    page: fitz.Page,
    fill: tuple[float, float, float],
) -> bool:
    for xref in page.get_contents():
        raw = document.xref_stream(xref)
        if not raw:
            continue
        new, changed = _replace_fill(raw, fill)
        if changed:
            document.update_stream(xref, new)
            return True
    return False


def _replace_fill(raw: bytes, fill: tuple[float, float, float]) -> tuple[bytes, bool]:
    """Ne change que la première teinte très proche du fond, peinte en premier."""
    changed = False

    def repl(match: re.Match[bytes]) -> bytes:
        nonlocal changed
        if changed:
            return match.group(0)
        values = tuple(float(match.group(i)) for i in (1, 2, 3))
        if any(abs(values[i] - fill[i]) > 0.01 for i in range(3)):
            return match.group(0)
        changed = True
        return b"1 1 1 " + match.group(4)

    return _FILL_COLOR.sub(repl, raw), changed


def paper_rgbs() -> list[tuple[int, int, int]]:
    colors: list[tuple[int, int, int]] = []
    for fill in PAPER_FILL.values():
        rgb = tuple(max(0, min(255, int(round(channel * 255)))) for channel in fill)
        if max(rgb) - min(rgb) < 12:
            continue
        if rgb not in colors:
            colors.append(rgb)
    return colors


@dataclass(frozen=True)
class Accelerator:
    backend: str  # cpu, torch, cupy, jax
    gpu_name: str | None
    detail: str


_ACCEL: Accelerator | None = None


def _nvidia_smi_name() -> str | None:
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    except Exception:
        return None
    if done.returncode != 0:
        return None
    for line in done.stdout.splitlines():
        name = line.strip()
        if name:
            return name
    return None


def _torch_gpu_name() -> str | None:
    try:
        import torch
    except Exception:
        return None
    try:
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0) or "CUDA"
    except Exception:
        return None
    return None


def _cupy_gpu_name() -> str | None:
    try:
        import cupy as cp
    except Exception:
        return None
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            return None
        props = cp.cuda.runtime.getDeviceProperties(0)
        name = props.get("name", b"CUDA")
        if isinstance(name, bytes):
            name = name.decode("utf-8", "replace")
        return name or "CUDA"
    except Exception:
        return None


def _jax_gpu_name() -> str | None:
    try:
        import jax
    except Exception:
        return None
    try:
        gpus = [device for device in jax.devices() if getattr(device, "platform", "") == "gpu"]
    except Exception:
        return None
    if not gpus:
        return None
    return getattr(gpus[0], "device_kind", None) or "CUDA"


def _cpu_detail(hardware: str | None) -> str:
    if hardware:
        return f"Carte {hardware} présente, aucun outil CUDA ne s'y connecte."
    if os.environ.get("COLAB_GPU"):
        return "Colab annonce une carte, mais elle ne répond pas. Redémarre la session."
    if Path("/content").is_dir():
        return (
            "Pas de carte CUDA dans cette session. "
            "Colab : Exécution, Modifier le type d'exécution, T4 GPU, puis redémarrer."
        )
    return "Pas de carte CUDA."


def accelerator() -> Accelerator:
    """Choisit la carte s'il y en a une, sinon le processeur."""
    global _ACCEL
    if _ACCEL is not None:
        return _ACCEL
    hardware = _nvidia_smi_name()
    backend: str | None = None
    for probe, kind in (
        (_torch_gpu_name, "torch"),
        (_cupy_gpu_name, "cupy"),
        (_jax_gpu_name, "jax"),
    ):
        name = probe()
        if not name:
            continue
        hardware = hardware or name
        backend = kind
        break
    if backend is None:
        _ACCEL = Accelerator("cpu", None, _cpu_detail(hardware))
    else:
        _ACCEL = Accelerator(backend, hardware or "CUDA", "")
    return _ACCEL


def render_workers(page_count: int, on_gpu: bool = False) -> int:
    """Nombre de pages dessinées en même temps. MuPDF reste sur le processeur."""
    if os.environ.get("ONENOTE_SERIAL") == "1":
        return 1
    cores = os.cpu_count() or 1
    if page_count < 2 or cores < 2:
        return 1
    # Chaque cœur rouvre le canevas. Sur GPU, deux contextes CUDA suffisent.
    cap = 2 if on_gpu else 6
    return min(page_count, cores, cap)


def compute_label(page_count: int, clean_paper: bool) -> str:
    chosen = accelerator()
    on_gpu = chosen.backend != "cpu" and clean_paper
    workers = render_workers(page_count, on_gpu)
    hearts = "1 cœur" if workers == 1 else f"{workers} cœurs"
    if on_gpu and chosen.gpu_name:
        return f"GPU {chosen.gpu_name} pour le fond, dessin sur {hearts}"
    return f"CPU, {hearts}. {chosen.detail}"


def whiten_background(
    pix: fitz.Pixmap,
    colors: list[tuple[int, int, int]],
    device: str = "cpu",
) -> None:
    """Ramène à blanc les pixels encore trop proches du fond, sans toucher au trait."""
    if not colors or pix.n < 3:
        return
    if device == "torch" and _whiten_cuda(pix, colors):
        return
    if device == "cupy" and _whiten_cupy(pix, colors):
        return
    if device == "jax" and _whiten_jax(pix, colors):
        return
    if not _whiten_numpy(pix, colors):
        _whiten_python(pix, colors)


def _whiten_cuda(pix: fitz.Pixmap, colors: list[tuple[int, int, int]]) -> bool:
    try:
        import numpy as np
        import torch
    except Exception:
        return False
    if not torch.cuda.is_available():
        return False
    view = np.ndarray((pix.height, pix.width, pix.n), dtype=np.uint8, buffer=pix.samples_mv)
    cpu = torch.from_numpy(view)
    gpu = cpu.to("cuda")
    plane = gpu[:, :, :3].to(torch.int16)
    mask = torch.zeros(plane.shape[:2], dtype=torch.bool, device=gpu.device)
    for red, green, blue in colors:
        mask |= (
            (plane[:, :, 0] - red).abs().le(8)
            & (plane[:, :, 1] - green).abs().le(8)
            & (plane[:, :, 2] - blue).abs().le(8)
        )
    gpu[:, :, 0].masked_fill_(mask, 255)
    gpu[:, :, 1].masked_fill_(mask, 255)
    gpu[:, :, 2].masked_fill_(mask, 255)
    cpu.copy_(gpu.cpu())
    return True


def _paper_mask_numpy(plane: object, colors: list[tuple[int, int, int]]) -> object:
    """Masque des pixels proches du fond. `plane` est un tableau CuPy ou NumPy."""
    mask = None
    for red, green, blue in colors:
        near = (
            (abs(plane[:, :, 0] - red) <= 8)
            & (abs(plane[:, :, 1] - green) <= 8)
            & (abs(plane[:, :, 2] - blue) <= 8)
        )
        mask = near if mask is None else mask | near
    return mask


def _whiten_cupy(pix: fitz.Pixmap, colors: list[tuple[int, int, int]]) -> bool:
    try:
        import cupy as cp
        import numpy as np
    except Exception:
        return False
    view = np.ndarray((pix.height, pix.width, pix.n), dtype=np.uint8, buffer=pix.samples_mv)
    gpu = cp.asarray(view)
    plane = gpu[:, :, :3].astype(cp.int16)
    mask = _paper_mask_numpy(plane, colors)
    for channel in range(3):
        gpu[:, :, channel] = cp.where(mask, cp.uint8(255), gpu[:, :, channel])
    view[:] = cp.asnumpy(gpu)
    return True


def _whiten_jax(pix: fitz.Pixmap, colors: list[tuple[int, int, int]]) -> bool:
    try:
        import jax.numpy as jnp
        import numpy as np
    except Exception:
        return False
    view = np.ndarray((pix.height, pix.width, pix.n), dtype=np.uint8, buffer=pix.samples_mv)
    gpu = jnp.asarray(view)
    plane = gpu[:, :, :3].astype(jnp.int16)
    mask = None
    for red, green, blue in colors:
        near = (
            (jnp.abs(plane[:, :, 0] - red) <= 8)
            & (jnp.abs(plane[:, :, 1] - green) <= 8)
            & (jnp.abs(plane[:, :, 2] - blue) <= 8)
        )
        mask = near if mask is None else mask | near
    channels = [jnp.where(mask, jnp.uint8(255), gpu[:, :, channel]) for channel in range(3)]
    painted = jnp.stack(channels, axis=-1)
    if gpu.shape[-1] > 3:
        painted = jnp.concatenate([painted, gpu[:, :, 3:]], axis=-1)
    view[:] = np.asarray(painted)
    return True


def _whiten_numpy(pix: fitz.Pixmap, colors: list[tuple[int, int, int]]) -> bool:
    try:
        import numpy as np
    except ImportError:
        return False
    view = np.ndarray((pix.height, pix.width, pix.n), dtype=np.uint8, buffer=pix.samples_mv)
    plane = view[:, :, :3].astype(np.int16)
    mask = np.zeros(plane.shape[:2], dtype=bool)
    for red, green, blue in colors:
        mask |= (
            (np.abs(plane[:, :, 0] - red) <= 8)
            & (np.abs(plane[:, :, 1] - green) <= 8)
            & (np.abs(plane[:, :, 2] - blue) <= 8)
        )
    rows, cols = np.nonzero(mask)
    view[rows, cols, 0] = 255
    view[rows, cols, 1] = 255
    view[rows, cols, 2] = 255
    return True


def _whiten_python(pix: fitz.Pixmap, colors: list[tuple[int, int, int]]) -> None:
    data = bytearray(pix.samples_mv)
    step = pix.n
    for offset in range(0, len(data), step):
        pixel = (data[offset], data[offset + 1], data[offset + 2])
        for color in colors:
            if all(abs(pixel[channel] - color[channel]) <= 8 for channel in range(3)):
                data[offset] = data[offset + 1] = data[offset + 2] = 255
                break
    pix.samples_mv[:] = data


_WORKER_DOC: fitz.Document | None = None
_WORKER_DEVICE = "cpu"


def _init_renderer(pdf_bytes: bytes, device: str) -> None:
    global _WORKER_DOC, _WORKER_DEVICE
    _WORKER_DOC = fitz.open("pdf", pdf_bytes)
    _WORKER_DEVICE = device


def _render_page(task: tuple[int, tuple[tuple[int, int, int], ...]]) -> tuple[int, bytes]:
    index, colors = task
    if _WORKER_DOC is None:
        raise RuntimeError("rendu sans document")
    pix = _page_pixmap(_WORKER_DOC[index])
    whiten_background(pix, list(colors), _WORKER_DEVICE)
    return index, pix.tobytes("jpeg", jpg_quality=JPEG_QUALITY)


def _page_pixmap(page: fitz.Page) -> fitz.Pixmap:
    zoom = RASTER_DPI / 72.0
    return page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False, colorspace=fitz.csRGB)


def _render_serial(
    vector: fitz.Document,
    colors: list[tuple[int, int, int]],
    device: str,
) -> list[bytes]:
    images: list[bytes] = []
    total = vector.page_count
    for index, page in enumerate(vector, start=1):
        pix = _page_pixmap(page)
        whiten_background(pix, colors, device)
        images.append(pix.tobytes("jpeg", jpg_quality=JPEG_QUALITY))
        print(f"\r  image {index}/{total}", end="", flush=True)
    print()
    return images


def _render_parallel(
    pdf_bytes: bytes,
    page_count: int,
    colors: list[tuple[int, int, int]],
    device: str,
    workers: int,
) -> list[bytes]:
    images: list[bytes] = [b""] * page_count
    packed = tuple(colors)
    context = mp.get_context("spawn")
    tasks = ((index, packed) for index in range(page_count))
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_init_renderer,
        initargs=(pdf_bytes, device),
    ) as pool:
        futures = [pool.submit(_render_page, task) for task in tasks]
        done = 0
        for future in as_completed(futures):
            index, image = future.result()
            images[index] = image
            done += 1
            print(f"\r  image {done}/{page_count}", end="", flush=True)
    print()
    if any(not image for image in images):
        raise RuntimeError("page manquante")
    return images


def rasterize(
    vector: fitz.Document,
    destination: Path | None = None,
    title: str = "A4",
) -> bytes:
    """Produit un PDF image. Écrit le fichier seulement si un chemin est donné."""
    colors = paper_rgbs()
    total = vector.page_count
    chosen = accelerator()
    on_gpu = chosen.backend != "cpu" and bool(colors)
    device = chosen.backend if on_gpu else "cpu"
    workers = render_workers(total, on_gpu)
    images: list[bytes] | None = None
    if workers > 1:
        try:
            images = _render_parallel(vector.tobytes(deflate=True), total, colors, device, workers)
        except Exception as exc:
            print(f"\n  Rendu sur un seul cœur ({type(exc).__name__}).")
            images = None
    if images is None:
        images = _render_serial(vector, colors, device)
    raster = fitz.open()
    for image, page in zip(images, vector, strict=True):
        sheet = raster.new_page(width=page.rect.width, height=page.rect.height)
        sheet.insert_image(sheet.rect, stream=image)
    raster.set_metadata({"title": title})
    pdf = raster.tobytes(garbage=4, deflate=True)
    raster.close()
    if destination is not None:
        destination.write_bytes(pdf)
    return pdf


def measure(
    pages: list[tuple[int, list[fitz.Rect], fitz.Rect]],
) -> tuple[list[float], float, tuple[float, float]]:
    widths: list[float] = []
    height = 0.0
    page_w = 0.0
    page_h = 0.0
    for _index, rects, page_rect in pages:
        page_w = max(page_w, page_rect.width)
        page_h += page_rect.height
        blocks = glue_blocks(rects, GLUE)
        widths.extend(block.width for block in blocks)
        if rects:
            height += max(rect.y1 for rect in rects) - min(rect.y0 for rect in rects)
    return widths, height, (page_w, page_h)


def make_plan(pages: list[tuple[int, list[fitz.Rect], fitz.Rect]]) -> Plan:
    widths, ink_height, page_pt = measure(pages)
    pieces, typical, ref_scale = build_pieces(pages)
    sheets = [fit_sheet(sheet) for sheet in pack_sheets(pieces)]
    ordered = sorted(widths) or [0.0]
    floor = ref_scale * (1.0 - ZOOM_SPAN)
    fitted = [piece for sheet in sheets for piece in sheet]
    return Plan(
        pieces=pieces,
        sheets=sheets,
        ref_scale=ref_scale,
        typical_mm=pt_to_mm(typical),
        page_mm=(pt_to_mm(page_pt[0]), pt_to_mm(page_pt[1])),
        ink_width_mm=(
            pt_to_mm(ordered[0]),
            pt_to_mm(percentile(ordered, 0.5)),
            pt_to_mm(ordered[-1]),
        ),
        ink_height_mm=pt_to_mm(ink_height),
        n_large=sum(1 for piece in pieces if piece.kind == "large"),
        n_narrow=sum(1 for piece in pieces if piece.kind == "etroit"),
        n_very_small=sum(
            1 for piece in fitted if piece.kind == "large" and piece.scale < floor - 1e-6
        ),
    )


def read_canvas(source: fitz.Document) -> list[tuple[int, list[fitz.Rect], fitz.Rect]]:
    if source.needs_pass:
        raise DecoupeError("Ce PDF est protégé par un mot de passe.")
    if source.page_count == 0:
        raise DecoupeError("Ce PDF ne contient aucune page.")

    pages: list[tuple[int, list[fitz.Rect], fitz.Rect]] = []
    for index, page in enumerate(source):
        if page.rotation:
            page.remove_rotation()
        print(
            f"  page {index + 1}/{source.page_count} : "
            f"{format_length(page.rect.width)} × {format_length(page.rect.height)}"
        )
        rects = collect_ink(page, index)
        if not rects:
            print("  Aucun trait sur cette page, elle est ignorée.")
            continue
        pages.append((index, rects, fitz.Rect(page.rect)))

    if not pages:
        raise DecoupeError("Aucune écriture ni dessin repéré dans ce PDF.")
    return pages


def convert_document(source: fitz.Document, title: str = "canevas") -> bytes:
    """Découpe un canevas déjà ouvert et renvoie le PDF A4, sans fichier durable."""
    print("Ouverture et repérage de l'écriture…")
    PAPER_FILL.clear()
    pages = read_canvas(source)
    plan = make_plan(pages)
    destination_name = f"{title} - A4.pdf"
    describe(plan, destination_name)
    print()
    print("Création des pages…")
    pdf = write_pdf(source, plan.sheets, title=f"{title} - A4")
    size_mb = len(pdf) / (1024 * 1024)
    print(f"Terminé : {destination_name}")
    print(f"{len(plan.sheets)} pages, {size_mb:.1f} Mo.".replace(".", ","))
    return pdf


def convert_pdf_bytes(data: bytes, title: str = "canevas") -> bytes:
    """Découpe un PDF reçu en mémoire. Rien n'est écrit sur le disque."""
    if not data:
        raise DecoupeError("Le fichier PDF est vide.")
    try:
        source = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise DecoupeError("Ce fichier n'est pas un PDF lisible.") from exc
    try:
        return convert_document(source, title)
    finally:
        source.close()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")

    print("Découpe d'un canevas PDF en A4 horizontal.")
    print()
    path = ask_pdf()
    destination = path.with_name(f"{path.stem} - A4.pdf")

    print("Ouverture et repérage de l'écriture…")
    PAPER_FILL.clear()
    source = fitz.open(path)
    try:
        pages = read_canvas(source)
    except DecoupeError as exc:
        source.close()
        sys.exit(str(exc))

    plan = make_plan(pages)
    describe(plan, str(destination))
    print()
    print("Entrée = créer ce PDF.  n = abandon")
    answer = input("> ").strip().lower()
    if answer in {"n", "non", "q"}:
        source.close()
        print("Abandon.")
        return

    if destination.exists():
        print(f"{destination.name} existe déjà.")
        overwrite = input("Écraser ? (o/N) > ").strip().lower()
        if overwrite not in {"o", "oui"}:
            source.close()
            print("Abandon.")
            return

    print("Création des pages…")
    write_pdf(source, plan.sheets, destination)
    source.close()
    size_mb = destination.stat().st_size / (1024 * 1024)
    print(f"Terminé : {destination}")
    print(f"{len(plan.sheets)} pages, {size_mb:.1f} Mo.".replace(".", ","))
    if sys.stdin.isatty():
        input("Entrée pour fermer.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrompu.")
        raise SystemExit(130) from None
