"""Layout helpers and styles for building the XY Retail project report PDF."""
from __future__ import annotations

import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image as PILImage

from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer,
                                Image, Table, TableStyle, PageBreak, KeepTogether,
                                NextPageTemplate, HRFlowable)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
EQ_DIR = FIG / "eq"
EQ_DIR.mkdir(exist_ok=True)

# ----------------------------------------------------------------------------- palette
NAVY = HexColor("#12263A")
NAVY_SOFT = HexColor("#2C4055")
ORANGE = HexColor("#E4572E")
TEAL = HexColor("#2A7F8F")
GREY = HexColor("#5C6B7A")
GREY_L = HexColor("#8B98A8")
INK = HexColor("#23313E")
LIGHT = HexColor("#F2F5F8")
MID = HexColor("#DDE4EA")
LINE = HexColor("#C9D2DA")
PALE_ORANGE = HexColor("#FCEDE7")
PALE_TEAL = HexColor("#E4F0F2")

PAGE_W, PAGE_H = A4
LM = RM = 52
TM = 64
BM = 56
CW = PAGE_W - LM - RM          # ~491 pt content width

# ----------------------------------------------------------------------------- fonts
_FONTS = {
    "SegoeUI": "segoeui.ttf", "SegoeUI-Bold": "segoeuib.ttf",
    "SegoeUI-Italic": "segoeuii.ttf", "SegoeUI-BoldItalic": "segoeuiz.ttf",
    "Georgia": "georgia.ttf", "Georgia-Bold": "georgiab.ttf",
    "Consolas": "consola.ttf", "Consolas-Bold": "consolab.ttf",
}
for name, fn in _FONTS.items():
    pdfmetrics.registerFont(TTFont(name, str(Path(r"C:\Windows\Fonts") / fn)))
pdfmetrics.registerFontFamily("SegoeUI", normal="SegoeUI", bold="SegoeUI-Bold",
                              italic="SegoeUI-Italic", boldItalic="SegoeUI-BoldItalic")

# ----------------------------------------------------------------------------- styles
S = {}
S["body"] = ParagraphStyle("body", fontName="SegoeUI", fontSize=9.5, leading=14.0,
                           textColor=INK, alignment=TA_JUSTIFY, spaceAfter=6)
S["body_l"] = ParagraphStyle("body_l", parent=S["body"], alignment=TA_LEFT)
S["lead"] = ParagraphStyle("lead", parent=S["body"], fontSize=11.0, leading=16.2,
                           textColor=NAVY_SOFT, spaceAfter=9)
S["h1"] = ParagraphStyle("h1", fontName="SegoeUI-Bold", fontSize=17.5, leading=21.5,
                         textColor=NAVY, spaceBefore=2, spaceAfter=1, keepWithNext=1)
S["h2"] = ParagraphStyle("h2", fontName="SegoeUI-Bold", fontSize=11.4, leading=14.6,
                         textColor=NAVY, spaceBefore=11, spaceAfter=2.5, keepWithNext=1)
S["h3"] = ParagraphStyle("h3", fontName="SegoeUI-Bold", fontSize=9.8, leading=13.2,
                         textColor=ORANGE, spaceBefore=8, spaceAfter=1, keepWithNext=1)
S["bullet"] = ParagraphStyle("bullet", parent=S["body"], leftIndent=13, bulletIndent=1,
                             spaceAfter=3.4)
S["bullet_l"] = ParagraphStyle("bullet_l", parent=S["bullet"], alignment=TA_LEFT)
S["caption"] = ParagraphStyle("caption", fontName="SegoeUI-Italic", fontSize=7.9, leading=10.4,
                              textColor=GREY, alignment=TA_LEFT, spaceBefore=2, spaceAfter=9)
S["cell"] = ParagraphStyle("cell", fontName="SegoeUI", fontSize=7.9, leading=9.8,
                           textColor=INK, alignment=TA_LEFT)
S["cell_r"] = ParagraphStyle("cell_r", parent=S["cell"], alignment=TA_RIGHT)
S["cell_c"] = ParagraphStyle("cell_c", parent=S["cell"], alignment=TA_CENTER)
S["cell_small"] = ParagraphStyle("cell_small", parent=S["cell"], fontSize=7.4, leading=9.2)
S["cell_small_r"] = ParagraphStyle("cell_small_r", parent=S["cell_small"], alignment=TA_RIGHT)
S["thead"] = ParagraphStyle("thead", fontName="SegoeUI-Bold", fontSize=7.9, leading=9.5,
                            textColor=colors.white, alignment=TA_LEFT)
S["thead_r"] = ParagraphStyle("thead_r", parent=S["thead"], alignment=TA_RIGHT)
S["thead_c"] = ParagraphStyle("thead_c", parent=S["thead"], alignment=TA_CENTER)
S["box_body"] = ParagraphStyle("box_body", fontName="SegoeUI", fontSize=8.9, leading=12.8,
                               textColor=INK, alignment=TA_JUSTIFY, spaceAfter=3)
S["box_title"] = ParagraphStyle("box_title", fontName="SegoeUI-Bold", fontSize=8.4,
                                leading=11, textColor=ORANGE, spaceAfter=4)
S["toc0"] = ParagraphStyle("toc0", fontName="SegoeUI-Bold", fontSize=9.8, leading=19.5,
                           textColor=NAVY, spaceBefore=2.5)
S["toc1"] = ParagraphStyle("toc1", fontName="SegoeUI", fontSize=8.6, leading=12.8,
                           textColor=GREY, leftIndent=16)
S["ref"] = ParagraphStyle("ref", fontName="SegoeUI", fontSize=8.6, leading=12.0,
                          textColor=INK, leftIndent=16, firstLineIndent=-16, spaceAfter=4.5,
                          alignment=TA_LEFT)
S["code"] = ParagraphStyle("code", fontName="Consolas", fontSize=7.8, leading=10.6,
                           textColor=INK, alignment=TA_LEFT, spaceAfter=0)


# ----------------------------------------------------------------------------- flowables
def P(text, style="body"):
    return Paragraph(text, S[style] if isinstance(style, str) else style)


def B(text, style="bullet"):
    return Paragraph(text, S[style], bulletText="•")


def H1(num, title, toc=True):
    p = Paragraph(f'<font color="#E4572E">{num}</font>&nbsp;&nbsp;{title}', S["h1"])
    if toc:
        p._toc_level = 0
        p._toc_text = f"{num}   {title}"
    return [Spacer(1, 4), p,
            HRFlowable(width="100%", thickness=0.9, color=MID, spaceBefore=3, spaceAfter=9)]


def H2(title, toc=False, toc_text=None):
    p = Paragraph(title, S["h2"])
    if toc:
        p._toc_level = 1
        p._toc_text = toc_text or title
    return p


def H3(title):
    return Paragraph(title, S["h3"])


def eq(latex, fontsize=12.0, height=14.5, align="CENTER", sb=1, sa=6, color="#12263A"):
    # matplotlib mathtext does not know \Big / \big sizing macros
    for a, b in (("\\Big[", "\\left["), ("\\Big]", "\\right]"), ("\\Big\\{", "\\left\\{"),
                 ("\\Big\\}", "\\right\\}"), ("\\Big(", "\\left("), ("\\Big)", "\\right)"),
                 ("\\big[", "\\left["), ("\\big]", "\\right]"), ("\\big\\{", "\\left\\{"),
                 ("\\big\\}", "\\right\\}"), ("\\big(", "\\left("), ("\\big)", "\\right)"),
                 ("\\Big|", "\\mid"), ("\\Pr", "\\mathrm{Pr}")):
        latex = latex.replace(a, b)
    import re as _re
    latex = _re.sub(r"\\ge(?![q])", r"\\geq", latex)
    latex = _re.sub(r"\\le(?![qf])", r"\\leq", latex)
    key = hashlib.md5(f"{latex}|{fontsize}|{color}".encode()).hexdigest()[:12]
    path = EQ_DIR / f"eq_{key}.png"
    if not path.exists():
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, f"${latex}$", fontsize=fontsize, color=color)
        fig.savefig(path, dpi=460, transparent=True, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
    w, h = PILImage.open(path).size
    width = height * w / h
    if width > CW - 26:
        scale = (CW - 26) / width
        width *= scale; height *= scale
    img = Image(str(path), width=width, height=height)
    img.hAlign = align
    return [Spacer(1, sb), img, Spacer(1, sa)]


def _caption(caption, label):
    if label and caption.startswith(label + "."):
        return f'<b><font color="#12263A">{label}.</font></b>' + caption[len(label) + 1:]
    if label:
        return f'<b><font color="#12263A">{label}.</font></b> {caption}'
    return caption


def fig_block(path, caption, width_frac=1.0, label=None):
    path = FIG / path if not str(path).startswith(str(FIG)) else path
    w, h = PILImage.open(path).size
    width = CW * width_frac
    height = width * h / w
    img = Image(str(path), width=width, height=height)
    img.hAlign = "CENTER"
    cap = _caption(caption, label)
    return KeepTogether([img, Spacer(1, 3), Paragraph(cap, S["caption"])])


def table(rows, widths, align=None, header_rows=1, font_size="normal", zebra=True,
          bold_rows=(), row_bg=None, pad=3.0, spans=(), line_below_rows=()):
    """rows: list of lists of strings (ReportLab markup allowed).
    align: dict col_index -> 'l' | 'r' | 'c'."""
    align = align or {}
    small = font_size == "small"
    c_l = S["cell_small"] if small else S["cell"]
    c_r = S["cell_small_r"] if small else S["cell_r"]
    c_c = S["cell_c"]
    th_l = S["thead"]; th_r = S["thead_r"]; th_c = S["thead_c"]
    cmap = {"l": c_l, "r": c_r, "c": c_c}
    hmap = {"l": th_l, "r": th_r, "c": th_c}
    cells = []
    for i, row in enumerate(rows):
        out = []
        for j, c in enumerate(row):
            a = align.get(j, "l")
            if i < header_rows:
                out.append(Paragraph(str(c), hmap[a]))
            else:
                st = cmap[a]
                if i in bold_rows:
                    st = ParagraphStyle("b", parent=st, fontName="SegoeUI-Bold")
                out.append(Paragraph(str(c), st))
        cells.append(out)
    t = Table(cells, colWidths=widths, repeatRows=header_rows)
    style = [("BACKGROUND", (0, 0), (-1, header_rows - 1), NAVY),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), pad), ("BOTTOMPADDING", (0, 0), (-1, -1), pad),
             ("LEFTPADDING", (0, 0), (-1, -1), 4.5), ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
             ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.6, NAVY),
             ("LINEBELOW", (0, len(rows) - 1), (-1, len(rows) - 1), 0.7, LINE)]
    if zebra:
        for i in range(header_rows, len(rows)):
            if (i - header_rows) % 2 == 1:
                style.append(("BACKGROUND", (0, i), (-1, i), HexColor("#F4F6F9")))
    if row_bg:
        for i, col in row_bg.items():
            style.append(("BACKGROUND", (0, i), (-1, i), col))
    for i in line_below_rows:
        style.append(("LINEBELOW", (0, i), (-1, i), 0.5, LINE))
    for (r1, c1, r2, c2) in spans:
        style.append(("SPAN", (r1, c1), (r2, c2)))
    t.setStyle(TableStyle(style))
    return t


def table_block(tbl, caption, label=None, space_after=10):
    cap = _caption(caption, label)
    return KeepTogether([tbl, Spacer(1, 3), Paragraph(cap, S["caption"]), Spacer(1, space_after - 8)])


def box(title, paragraphs, bg=LIGHT, accent=ORANGE, title_color=None, width=CW):
    inner = []
    if title:
        st = ParagraphStyle("bt", parent=S["box_title"], textColor=title_color or accent)
        inner.append(Paragraph(title, st))
    for i, p in enumerate(paragraphs):
        st = S["box_body"]
        if i == len(paragraphs) - 1:
            st = ParagraphStyle("bb", parent=S["box_body"], spaceAfter=0)
        inner.append(Paragraph(p, st))
    t = Table([[inner]], colWidths=[width])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("LEFTPADDING", (0, 0), (-1, -1), 11), ("RIGHTPADDING", (0, 0), (-1, -1), 11),
        ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
        ("LINEBEFORE", (0, 0), (0, -1), 3.0, accent)]))
    return t


def stat_cards(cards):
    cells = []
    for big, small in cards:
        cells.append([
            Paragraph(big, ParagraphStyle("big", fontName="SegoeUI-Bold", fontSize=22,
                                          leading=25, textColor=ORANGE, spaceAfter=1)),
            Paragraph(small, ParagraphStyle("small", fontName="SegoeUI", fontSize=7.6,
                                            leading=9.8, textColor=GREY)),
        ])
    t = Table([cells], colWidths=[CW / len(cards)] * len(cards))
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 9), ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
        ("LINEAFTER", (0, 0), (-2, -1), 1.5, colors.white),
        ("LINEBEFORE", (0, 0), (0, -1), 2.2, ORANGE)]))
    return t


def spacer(h=6):
    return Spacer(1, h)


# ----------------------------------------------------------------------------- cover chart
def make_cover_chart():
    path = FIG / "cover_chart.png"
    rng = np.random.default_rng(4)
    t_obs = np.arange(26)
    y_obs = 100 + 1.55 * t_obs + np.cumsum(rng.normal(0, 1.1, 26))
    y_obs = y_obs - y_obs[-1] + 140
    t_fc = np.arange(25, 44)
    base = y_obs[-1]
    y_fc = base + 0.55 * (t_fc - 25) ** 0.92
    sd = 1.9 * np.sqrt(t_fc - 25)
    fig, ax = plt.subplots(figsize=(7.6, 2.05))
    fig.patch.set_alpha(0); ax.set_facecolor("none")
    ax.fill_between(t_fc, y_fc - 1.65 * sd, y_fc + 1.65 * sd, color="#E4572E", alpha=0.16, lw=0)
    ax.fill_between(t_fc, y_fc - 1.0 * sd, y_fc + 1.0 * sd, color="#E4572E", alpha=0.32, lw=0)
    ax.plot(t_obs, y_obs, color="#F4F7FA", lw=1.6)
    ax.plot(t_fc, y_fc, color="#E4572E", lw=1.6, ls=(0, (4, 2.5)))
    ax.plot([t_obs[-1]], [y_obs[-1]], "o", ms=7, mfc="#12263A", mec="#F4F7FA", mew=1.6, zorder=5)
    ax.axvline(t_obs[-1], color="#8FA3B5", lw=0.9, ls=(0, (2, 2.5)))
    ymin = min(y_obs.min(), (y_fc - 1.65 * sd).min())
    ymax = max(y_obs.max(), (y_fc + 1.65 * sd).max())
    ax.set_ylim(ymin - 26, ymax + 20)
    ax.set_xlim(-0.5, 45.5)
    ax.text(t_obs[-1] + 0.4, ymax + 9, "TODAY", color="#C9D4DE", fontsize=8.5,
            fontweight="bold", ha="left")
    ax.text(35.5, y_fc[10] + 1.65 * sd[10] - 1, "90%", color="#E4572E", fontsize=8, fontweight="bold", ha="left")
    ax.text(35.5, y_fc[10] - 0.75 * sd[10] - 3, "50%", color="#E4572E", fontsize=8, fontweight="bold", ha="left")
    ax.text(1.5, ymin - 21, "OBSERVED", color="#8FA3B5", fontsize=8, fontweight="bold")
    ax.text(27.5, ymin - 21, "FORECAST", color="#8FA3B5", fontsize=8, fontweight="bold")
    ax.axis("off")
    fig.savefig(path, dpi=260, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------- document template
class ReportDoc(BaseDocTemplate):
    def __init__(self, filename, **kw):
        super().__init__(filename, pagesize=A4, leftMargin=LM, rightMargin=RM,
                         topMargin=TM, bottomMargin=BM,
                         title="Clearing the Season — XY Retail Project Report",
                         author="Anik Das", subject="Demand recovery and markdown optimisation in luxury retail")
        cover_frame = Frame(LM, 40, PAGE_W - LM - RM, PAGE_H - 80, id="cover")
        body_frame = Frame(LM, BM - 8, CW, PAGE_H - TM - BM + 14, id="body")
        self.addPageTemplates([
            PageTemplate(id="Cover", frames=[cover_frame], onPage=self.draw_cover),
            PageTemplate(id="Body", frames=[body_frame], onPage=self.draw_body),
        ])

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and hasattr(flowable, "_toc_level"):
            self.notify("TOCEntry", (flowable._toc_level, flowable.getPlainText(), self.page))

    # ---- cover page ---------------------------------------------------------
    def draw_cover(self, canv, doc):
        canv.saveState()
        canv.setFillColor(NAVY); canv.rect(0, 0, PAGE_W, PAGE_H, fill=1, stroke=0)
        # top mark
        canv.setFillColor(ORANGE); canv.roundRect(LM, PAGE_H - 92, 33, 16, 2, fill=1, stroke=0)
        canv.setFillColor(colors.white); canv.setFont("SegoeUI-Bold", 8.6)
        canv.drawCentredString(LM + 16.5, PAGE_H - 87.3, "XY")
        canv.setFont("SegoeUI-Bold", 8.0); canv.setFillColor(ORANGE)
        canv.drawString(LM + 43, PAGE_H - 87.3, "P R O J E C T   R E P O R T")
        canv.setFont("SegoeUI", 7.8); canv.setFillColor(HexColor("#9FB0C0"))
        canv.drawRightString(PAGE_W - RM, PAGE_H - 87.3, "XY RETAIL  ·  DATA SCIENCES GROUP")
        canv.setStrokeColor(HexColor("#3C4E60")); canv.setLineWidth(0.7)
        canv.line(LM, PAGE_H - 110, PAGE_W - RM, PAGE_H - 110)

        # kicker + title
        canv.setFillColor(ORANGE); canv.setFont("SegoeUI-Bold", 9.2)
        canv.drawString(LM, PAGE_H - 168, "DATA SCIENCES GROUP  ·  OPEN PROBLEMS 03 AND 04")
        canv.setFillColor(colors.white); canv.setFont("SegoeUI-Bold", 43)
        canv.drawString(LM, PAGE_H - 228, "Clearing the Season")
        canv.setFont("SegoeUI", 16.2); canv.setFillColor(HexColor("#C9D4DE"))
        canv.drawString(LM, PAGE_H - 262, "Recovering hidden demand and optimising")
        canv.drawString(LM, PAGE_H - 284, "markdowns in luxury retail")
        canv.setFillColor(ORANGE); canv.rect(LM, PAGE_H - 306, 56, 3.0, fill=1, stroke=0)

        # problem tags
        y = PAGE_H - 340
        canv.setFont("SegoeUI-Bold", 9.2)
        canv.setFillColor(ORANGE); canv.drawString(LM, y, "03")
        canv.setFillColor(HexColor("#E9EEF3")); canv.setFont("SegoeUI", 9.2)
        canv.drawString(LM + 22, y, "Seeing demand behind a sell-out — a censored demand model estimated with EM")
        canv.setFillColor(ORANGE); canv.setFont("SegoeUI-Bold", 9.2)
        canv.drawString(LM, y - 17, "04")
        canv.setFillColor(HexColor("#E9EEF3")); canv.setFont("SegoeUI", 9.2)
        canv.drawString(LM + 22, y - 17, "When to mark down, and how deep — a finite-horizon dynamic program")

        # chart
        chart = make_cover_chart()
        cw_chart = CW
        _w, _h = PILImage.open(chart).size
        canv.drawImage(str(chart), LM, 238, width=cw_chart, height=cw_chart * _h / _w,
                       mask="auto")

        # author block
        canv.setStrokeColor(HexColor("#3C4E60")); canv.setLineWidth(0.7)
        canv.line(LM, 190, PAGE_W - RM, 190)
        canv.setFillColor(colors.white); canv.setFont("SegoeUI-Bold", 15)
        canv.drawString(LM, 158, "Anik Das")
        canv.setFont("SegoeUI", 9.4); canv.setFillColor(HexColor("#C9D4DE"))
        canv.drawString(LM, 141, "M.Sc. Data Science & AI  ·  BITS Pilani Digital")
        canv.drawString(LM, 126, "Roll No. 2025EM1100026  ·  Cohort 1")
        canv.setFont("SegoeUI", 8.2); canv.setFillColor(HexColor("#8FA3B5"))
        canv.drawString(LM, 104, "Submitted through the Placement Support Cell, BITS Pilani Digital")
        canv.setFont("SegoeUI-Bold", 9.4); canv.setFillColor(colors.white)
        canv.drawRightString(PAGE_W - RM, 158, "30 December 2026")
        canv.setFont("SegoeUI", 8.2); canv.setFillColor(HexColor("#8FA3B5"))
        canv.drawRightString(PAGE_W - RM, 104, "Calibrated simulator  ·  reproducible code included")
        canv.restoreState()

    # ---- body pages ----------------------------------------------------------
    def draw_body(self, canv, doc):
        canv.saveState()
        canv.setStrokeColor(MID); canv.setLineWidth(0.6)
        canv.line(LM, PAGE_H - 42, PAGE_W - RM, PAGE_H - 42)
        canv.setFont("SegoeUI-Bold", 7.0); canv.setFillColor(NAVY)
        canv.drawString(LM, PAGE_H - 35.5, "CLEARING THE SEASON")
        canv.setFont("SegoeUI", 7.0); canv.setFillColor(GREY)
        canv.drawRightString(PAGE_W - RM, PAGE_H - 35.5,
                             "Project report  ·  XY Retail Data Sciences Group  ·  Anik Das  ·  2025EM1100026")
        canv.line(LM, 40, PAGE_W - RM, 40)
        canv.setFont("SegoeUI", 7.0); canv.setFillColor(GREY)
        canv.drawString(LM, 29, "BITS Pilani Digital  ·  Placement Support Cell submission")
        canv.setFont("SegoeUI-Bold", 7.6); canv.setFillColor(NAVY)
        canv.drawRightString(PAGE_W - RM, 29, str(doc.page))
        canv.restoreState()


def make_toc():
    toc = TableOfContents()
    toc.levelStyles = [S["toc0"], S["toc1"]]
    toc.dotsMinLevel = 0
    return toc
