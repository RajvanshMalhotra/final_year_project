"""PPTX -> PDF without PowerPoint/Keynote (7 Dec): redraws every slide of OUR deck as absolutely positioned HTML
(text boxes, placeholders, images, tables at their exact positions and sizes) and prints it with headless Chrome.
Made for build_final_deck.js output (pptxgenjs, white editorial layout); not a general converter.

    python pptx_to_pdf.py deck.pptx out.pdf
"""
import base64
import html
import os
import subprocess
import sys
import tempfile

from pptx import Presentation
from pptx.util import Emu

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SERIF = "'Century Schoolbook', 'New Century Schoolbook', 'TeX Gyre Schola', Georgia, serif"
SANS = 'Arial, Helvetica, sans-serif'
NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
# placeholder defaults per slide master (from build_final_deck.js defineSlideMaster)
PH = {("TITLE_DARK", "title"): (54, "141414", SERIF, "bottom"), ("TITLE_DARK", "body"): (16, "6B6B67", SANS, "top"),
      ("SECTION_DARK", "title"): (44, "141414", SERIF, "bottom"), ("SECTION_DARK", "body"): (22, "141414", SERIF, "top"),
      ("CONTENT", "title"): (30, "141414", SERIF, "middle")}
inch = lambda emu: f"{Emu(emu).inches:.4f}in"


def font_of(face, default):
    if not face:
        return default
    if face in ("+mj-lt",) or "Schoolbook" in face:
        return SERIF
    if face == "+mn-lt" or face == "Arial":
        return SANS
    return f"'{face}', {default}"


def runs_html(p, dsize, dcolor, dfont):
    out = []
    for r in p.runs:
        rpr = r._r.find(NS + "rPr")
        size, color, font, bold = dsize, dcolor, dfont, False
        if rpr is not None:
            if rpr.get("sz"):
                size = int(rpr.get("sz")) / 100
            bold = rpr.get("b") == "1"
            c = rpr.find(f"{NS}solidFill/{NS}srgbClr")
            if c is not None:
                color = c.get("val")
            lat = rpr.find(NS + "latin")
            if lat is not None:
                font = font_of(lat.get("typeface"), dfont)
        t = html.escape(r.text).replace("\n", "<br>").replace("\v", "<br>")
        ws = "white-space:pre;" if "Menlo" in font else ""      # keep code indentation
        out.append(f'<span style="font-size:{size}pt;color:#{color};font-family:{font};{ws}'
                   f'font-weight:{700 if bold else 400}">{t}</span>')
    return "".join(out), dsize


def para_html(p, dsize, dcolor, dfont):
    ppr = p._p.find(NS + "pPr")
    align, bullet, after, indent = "left", False, 0, 0
    if ppr is not None:
        align = {"ctr": "center", "r": "right", "just": "justify"}.get(ppr.get("algn"), "left")
        bullet = ppr.find(NS + "buChar") is not None
        sa = ppr.find(f"{NS}spcAft/{NS}spcPts")
        if sa is not None:
            after = int(sa.get("val")) / 100
        if ppr.get("marL"):
            indent = int(ppr.get("marL"))
    body, size = runs_html(p, dsize, dcolor, dfont)
    if not p.runs:
        return f'<div style="font-size:{dsize}pt;line-height:1.2">&nbsp;</div>'
    if bullet:
        pad = inch(indent) if indent else "0.25in"
        return (f'<div style="text-align:{align};margin-bottom:{after}pt;padding-left:{pad};text-indent:-{pad};'
                f'line-height:1.2"><span style="display:inline-block;width:{pad};text-indent:0">•</span>{body}</div>')
    return f'<div style="text-align:{align};margin-bottom:{after}pt;line-height:1.2">{body}</div>'


def text_shape(sh, layout):
    dsize, dcolor, dfont, valign = 18, "141414", SANS, "top"
    if sh.is_placeholder:
        kind = "title" if sh.placeholder_format.type in (1, 3) else "body"
        dsize, dcolor, dfont, valign = PH.get((layout, kind), (dsize, dcolor, dfont, valign))
    bp = sh.text_frame._txBody.find(NS + "bodyPr")
    ins = {"l": 91440, "r": 91440, "t": 45720, "b": 45720}
    if bp is not None:
        for k in ins:
            if bp.get(k + "Ins") is not None:
                ins[k] = int(bp.get(k + "Ins"))
        valign = {"t": "top", "ctr": "middle", "b": "bottom"}.get(bp.get("anchor"), valign)
    paras = "".join(para_html(p, dsize, dcolor, dfont) for p in sh.text_frame.paragraphs)
    jc = {"top": "flex-start", "middle": "center", "bottom": "flex-end"}[valign]
    return (f'<div style="position:absolute;left:{inch(sh.left)};top:{inch(sh.top)};width:{inch(sh.width)};'
            f'height:{inch(sh.height)};display:flex;flex-direction:column;justify-content:{jc};box-sizing:border-box;'
            f'padding:{inch(ins["t"])} {inch(ins["r"])} {inch(ins["b"])} {inch(ins["l"])}">'
            f'<div>{paras}</div></div>')


def table_shape(sh):
    tbl = sh.table
    cols = [c.width for c in tbl.columns]
    rows = []
    for r in tbl.rows:
        cells = []
        for cell, w in zip(r.cells, cols):
            inner = "".join(para_html(p, 12, "141414", SANS) for p in cell.text_frame.paragraphs)
            cells.append(f'<td style="width:{inch(w)};padding:4pt 6pt;vertical-align:middle;'
                         f'border-bottom:0.5pt solid #D6D6D2;height:{inch(r.height)}">{inner}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return (f'<table style="position:absolute;left:{inch(sh.left)};top:{inch(sh.top)};width:{inch(sh.width)};'
            f'border-collapse:collapse;table-layout:fixed">{"".join(rows)}</table>')


def picture(sh):
    b64 = base64.b64encode(sh.image.blob).decode()
    return (f'<img src="data:{sh.image.content_type};base64,{b64}" style="position:absolute;left:{inch(sh.left)};'
            f'top:{inch(sh.top)};width:{inch(sh.width)};height:{inch(sh.height)};object-fit:contain">')


def filled_shape(sh):
    """Plain rectangle panels and horizontal rules (build_story_deck.js); None for anything else."""
    sp = sh._element.find(f".//{NS}prstGeom")
    geom = sp.get("prst") if sp is not None else None
    if geom == "line":
        ln = sh._element.find(f".//{NS}ln/{NS}solidFill/{NS}srgbClr")
        col = ln.get("val") if ln is not None else "D6D6D2"
        return (f'<div style="position:absolute;left:{inch(sh.left)};top:{inch(sh.top)};width:{inch(sh.width)};'
                f'border-top:0.75pt solid #{col}"></div>')
    fill = sh._element.find(f".//{{http://schemas.openxmlformats.org/presentationml/2006/main}}spPr/{NS}solidFill/{NS}srgbClr")
    if geom == "rect" and fill is not None:
        return (f'<div style="position:absolute;left:{inch(sh.left)};top:{inch(sh.top)};width:{inch(sh.width)};'
                f'height:{inch(sh.height)};background:#{fill.get("val")}"></div>')
    return None


def convert(src, dst):
    prs = Presentation(src)
    W, H = inch(prs.slide_width), inch(prs.slide_height)
    pages = []
    for n, slide in enumerate(prs.slides, 1):
        layout = slide.slide_layout.name
        parts = []
        for sh in slide.shapes:
            if sh.shape_type == 13:
                parts.append(picture(sh))
            elif sh.has_table if hasattr(sh, "has_table") else False:
                parts.append(table_shape(sh))
            elif sh.has_text_frame and sh.text_frame.text.strip():
                parts.append(text_shape(sh, layout))
            elif sh.shape_type in (1, 9) and filled_shape(sh):
                parts.append(filled_shape(sh))
        if layout == "CONTENT":
            parts.append(f'<div style="position:absolute;left:12.2in;top:6.95in;width:0.7in;text-align:right;'
                         f'font:10pt {SANS};color:#6B6B67">{n}</div>')
        pages.append(f'<section style="position:relative;width:{W};height:{H};overflow:hidden;background:#fff;'
                     f'page-break-after:always">{"".join(parts)}</section>')
    doc = (f'<!doctype html><html><head><meta charset="utf-8"><style>@page{{size:{W} {H};margin:0}}'
           f'body{{margin:0}}section:last-child{{page-break-after:auto}}</style></head><body>{"".join(pages)}</body></html>')
    tmp = tempfile.mkdtemp()
    page = os.path.join(tmp, "deck.html")
    open(page, "w").write(doc)
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", f"--user-data-dir={tmp}/chrome",
                    "--no-pdf-header-footer", f"--print-to-pdf={dst}", "file://" + page],
                   timeout=180, capture_output=True)
    print("wrote", dst, len(pages), "slides")


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
