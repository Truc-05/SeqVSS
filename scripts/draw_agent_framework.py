"""Draw the verifier execution study design as a vector PDF."""

import argparse
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


WIDTH, HEIGHT = 560, 225
INK = "#202835"
MUTED = "#4E5868"
EDGE = "#A4ACB7"
WHITE = "#FFFFFF"
AMBER = "#8C481E"
BLUE = "#235482"
GREEN = "#1E674D"
PLUM = "#764665"
PEACH = "#F8E9DC"
SKY = "#E5F0FA"
MINT = "#E9F3E7"


def build(output, font_dir):
    for name, filename in {
        "Body": "Arial.ttf",
        "Bold": "Arial Bold.ttf",
        "Title": "Georgia Bold.ttf",
        "Mono": "Courier New Bold.ttf",
    }.items():
        pdfmetrics.registerFont(TTFont(name, str(font_dir / filename)))
    c = Canvas(str(output), pagesize=(WIDTH, HEIGHT), invariant=1)
    c.setTitle("Design of the verifier execution experiments")

    def readable_size(size):
        return size + (.45 if size < 11 else .30)

    def text(x, y, value, size=8.5, font="Body", color=INK):
        c.setFont(font, readable_size(size))
        c.setFillColor(HexColor(color))
        c.drawString(x, HEIGHT - y, value)

    def frame(x, y, w, h, fill, edge=None, dash=False, radius=5):
        c.saveState()
        c.setFillColor(HexColor(fill))
        if edge:
            c.setStrokeColor(HexColor(edge))
            c.setLineWidth(.75)
        if dash:
            c.setDash(3, 2.5)
        c.roundRect(x, HEIGHT - y - h, w, h, radius, fill=1, stroke=bool(edge))
        c.restoreState()

    def arrow(start, segments, color, dashed=False, tip=True):
        c.saveState()
        c.setStrokeColor(HexColor(color))
        c.setFillColor(HexColor(color))
        c.setLineWidth(1.05)
        c.setLineCap(1)
        if dashed:
            c.setDash(2.9, 2.3)
        p = c.beginPath()
        p.moveTo(start[0], HEIGHT - start[1])
        for segment in segments:
            if len(segment) == 2:
                x, y = segment
                p.lineTo(x, HEIGHT - y)
            else:
                x1, y1, x2, y2, x, y = segment
                p.curveTo(x1, HEIGHT - y1, x2, HEIGHT - y2, x, HEIGHT - y)
        c.drawPath(p)
        if tip:
            previous = segments[-1][-4:-2] if len(segments[-1]) == 6 else (
                start if len(segments) == 1 else segments[-2][-2:]
            )
            dx, dy = x - previous[0], y - previous[1]
            length = (dx*dx + dy*dy)**.5
            ux, uy = dx/length, dy/length
            p = c.beginPath()
            p.moveTo(x, HEIGHT - y)
            for sign in (-1, 1):
                p.lineTo(x - 4.6*ux + sign*2.1*uy, HEIGHT - (y - 4.6*uy - sign*2.1*ux))
            p.close()
            c.drawPath(p, fill=1, stroke=0)
        c.restoreState()

    def dot(x, y, size, color):
        c.setFillColor(HexColor(color))
        c.circle(x, HEIGHT - y, size, fill=1, stroke=0)

    def agent(x, y, color, fill):
        arrow((x + 8, y + 1), [(x + 8, y + 5)], color, tip=False)
        dot(x + 8, y + 1, 1.15, color)
        frame(x + 1, y + 5, 14, 10, fill, color, radius=2.6)
        dot(x + 5.5, y + 9.3, .8, color)
        dot(x + 10.5, y + 9.3, .8, color)
        arrow((x + 6.6, y + 12.2), [(x + 9.4, y + 12.2)], color, tip=False)

    def stage(x, number, title, accent):
        dot(x + 7, 19, 6.6, accent)
        text(x + 4.6, 21.8, number, 7.6, "Bold", WHITE)
        text(x + 19, 23.7, title, 12.8, "Title", INK)

    def centered(x, y, value, size, font="Bold", color=INK):
        text(x - pdfmetrics.stringWidth(value, font, readable_size(size)) / 2, y, value, size, font, color)

    frame(1, 1, 558, 223, "#FFFFFF", "#D3D9E1", radius=8)
    for left, fill, edge in ((7, "#FFFCF6", "#E6D8C5"),
                             (196, "#F8FAFE", "#D4DFEF"),
                             (385, "#F7FCF9", "#D4E7DD")):
        frame(left, 8, 168, 178, fill, edge, radius=6)

    stage(13, "a", "Paired verdicts", AMBER)
    stage(202, "b", "Select and order", BLUE)
    stage(391, "c", "Stop once decided", GREEN)

    frame(17, 42, 148, 24, WHITE, "#E6D8C5", radius=4)
    centered(91, 57, "Same question + solution", 9.2, "Bold", AMBER)
    arrow((55, 66), [(55, 82)], AMBER)
    arrow((128, 66), [(128, 82)], BLUE)
    agent(47, 83, AMBER, PEACH)
    agent(120, 83, BLUE, SKY)
    centered(55, 113, "Anchor", 8.5, "Bold", AMBER)
    centered(128, 113, "Follow-up", 8.5, "Bold", BLUE)
    frame(17, 126, 148, 47, WHITE, "#E6D8C5", radius=4)
    text(25, 139, "After an anchor accept", 8.8, "Bold", AMBER)
    text(25, 152, "Caught error → added catch", 8.2)
    text(25, 164, "Rejected clean → added FA", 8.2)

    frame(206, 42, 148, 39, SKY, "#D4DFEF", radius=4)
    text(214, 55, "Calibration constraints", 9.1, "Bold", BLUE)
    text(214, 70, "Catch ≥ target  ·  FA ≤ limit", 8.5)
    arrow((280, 81), [(280, 94)], BLUE)
    text(212, 104, "Choose the fastest feasible panel", 8.5, "Bold", BLUE)
    text(212, 114, "or allocate across panels", 7.9)
    for x, letter in ((215, "A"), (265, "B"), (315, "C")):
        frame(x, 120, 27, 22, WHITE, BLUE, radius=4)
        centered(x+13.5, 135, letter, 10, "Mono", BLUE)
    arrow((246, 131), [(262, 131)], BLUE)
    arrow((296, 131), [(312, 131)], BLUE)
    frame(206, 150, 148, 23, WHITE, "#D4DFEF", radius=4)
    centered(280, 165, "Test on held-out questions", 8.5, "Bold", BLUE)

    text(395, 54, "OR example", 9.3, "Bold", GREEN)
    text(395, 69, "Verifier A rejects the answer.", 8.3)
    for y, name, skip in ((84, "Eager execution", False), (133, "Short-circuit execution", True)):
        text(395, y, name, 8.4, "Bold", GREEN if skip else MUTED)
        frame(395, y+6, 65, 23, MINT, GREEN, radius=4)
        centered(427.5, y+21, "A: reject", 8.0, "Mono", GREEN)
        arrow((464, y+17), [(476, y+17)], GREEN if skip else MUTED, dashed=skip)
        frame(479, y+6, 63, 23, "#F0F2F4" if skip else WHITE, "#B7C0CB",
              dash=skip, radius=4)
        centered(510.5, y+21, "Skip B" if skip else "Call B", 8.0, "Mono", MUTED)
    text(395, 174, "Same final verdict: reject", 8.4, "Bold", GREEN)

    arrow((176, 103), [(193, 103)], AMBER)
    arrow((365, 103), [(382, 103)], BLUE)
    frame(7, 193, 546, 23, "#F2F4F8", "#E0E5EB", radius=4)
    text(15, 208, "Replay", 8.6, "Bold", BLUE)
    text(53, 208, "Sum logged call times", 8.5)
    text(291, 208, "Live", 8.6, "Bold", GREEN)
    text(318, 208, "Measure dispatch-to-verdict wall time", 8.5)

    c.showPage()
    c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font-dir", type=Path, default=Path("/System/Library/Fonts/Supplemental"))
    args = parser.parse_args()
    build(args.output, args.font_dir)
