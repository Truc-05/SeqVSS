"""Draw the paired verification example as a vector PDF using PyMuPDF."""

import argparse
import json
from pathlib import Path

import pymupdf


WIDTH, HEIGHT = 560, 327
ROOT = Path(__file__).resolve().parents[1]
ITEM_ID = "GSM8K#test_1294#err"
INK, MUTED, LINE = "#20252C", "#414952", "#CEC7BB"
BLUE, PALE_BLUE = "#304D86", "#EAF0FA"
AMBER, PALE_AMBER = "#82430D", "#F9E9D5"
RED, PALE_RED = "#A13239", "#F9E7E5"
GREEN, PALE_GREEN = "#1C664E", "#E1F0E7"
FONT_FILES = {
    "Body": "Arial.ttf",
    "Strong": "Arial Bold.ttf",
    "Headline": "Georgia Bold.ttf",
    "Question": "Georgia Italic.ttf",
    "Mono": "Courier New Bold.ttf",
}


def recorded_example():
    source = ROOT / "data/processed/gsm8k_solutions.jsonl"
    archive = ROOT / (
        "data/raw_cascade_runs/gsm8k__gsm8k__ctx_truncate/"
        "GSM8K__cross_family_3__cross_family_3.jsonl"
    )
    with source.open() as handle:
        item, = (row for row in map(json.loads, handle)
                 if f"GSM8K#{row['split']}_{row['idx']}#err" == ITEM_ID)
    with archive.open() as handle:
        trace, = (row for row in map(json.loads, handle) if row["item_id"] == ITEM_ID)
    qwen, llama = sorted(trace["gates"], key=lambda gate: gate["gate_index"])[:2]
    assert item["is_error"] and item["pred"] == "32" and item["gold"] == "36"
    assert (qwen["verifier_id"], llama["verifier_id"]) == ("qwen7b", "llama31")
    assert qwen["accepted"] is True and llama["accepted"] is False
    return item, qwen["gate_index"], llama["gate_index"]


def build(output, font_dir):
    doc = pymupdf.open()
    page = doc.new_page(width=WIDTH, height=HEIGHT)
    doc.set_metadata({"title": "GSM8K test item 1294: shared prompt and recorded verdicts"})
    fonts = {}
    for name, file in FONT_FILES.items():
        path = str(font_dir / file)
        page.insert_font(fontname=name, fontfile=path)
        fonts[name] = pymupdf.Font(fontfile=path)
    item, qwen_gate, llama_gate = recorded_example()

    def rgb(color):
        return tuple(int(color[i:i+2], 16) / 255 for i in (1, 3, 5))

    def box(x, y, w, h, fill, stroke=None, radius=0):
        page.draw_rect((x, y, x+w, y+h), color=rgb(stroke) if stroke else None,
                       fill=rgb(fill), width=.7,
                       radius=min(radius/min(w,h), .49) if radius else None)

    def line(x1, y1, x2, y2, color=LINE, weight=0.7):
        page.draw_line((x1,y1), (x2,y2), color=rgb(color), width=weight, lineCap=1)

    def dot(x, y, r, color):
        page.draw_circle((x,y), r, color=None, fill=rgb(color))

    def text(x, y, value, size=9, font="Body", color=INK):
        bump = .30 if font == "Mono" else .55
        assert x + fonts[font].text_length(value, fontsize=size+bump) <= WIDTH, value
        page.insert_text((x,y), value, fontsize=size+bump, fontname=font, color=rgb(color))

    def agent(x, y, accent, pale):
        line(x + 8.5, y + 2, x + 8.5, y + 5, accent)
        dot(x + 8.5, y + 1, 1.25, accent)
        line(x, y + 11, x + 2, y + 11, accent)
        line(x + 15, y + 11, x + 17, y + 11, accent)
        box(x + 2, y + 5, 13, 11, pale, accent, 2.2)
        dot(x + 6.2, y + 10.4, 0.95, accent)
        dot(x + 10.8, y + 10.4, 0.95, accent)
        line(x + 7, y + 13.1, x + 10, y + 13.1, accent, 0.5)

    def route(start, curves, color, weight=1.1, dashed=True):
        stroke = page.new_shape()
        position = start
        for first, second, end in curves:
            stroke.draw_bezier(position, first, second, end)
            position = end
        stroke.finish(width=weight, color=rgb(color), lineCap=1, closePath=False,
                      dashes="[3.3 2.65] 0" if dashed else None)
        stroke.commit()
        _, (old_x, old_y), (x, y) = curves[-1]
        dx, dy = x - old_x, y - old_y
        length = (dx * dx + dy * dy) ** 0.5
        ux, uy = dx / length, dy / length
        points = [(x,y)]
        for sign in (-1, 1):
            points.append((x-4.7*ux+sign*2.25*uy, y-4.7*uy-sign*2.25*ux))
        arrow = page.new_shape()
        arrow.draw_polyline(points)
        arrow.finish(color=None, fill=rgb(color), closePath=True)
        arrow.commit()

    def paragraph(x, y, value, width, size, font="Body", color=INK, leading=10.8):
        bump = .30 if font == "Mono" else .55
        for raw in value.splitlines():
            if not raw.strip():
                y += leading * .46
                continue
            words = raw.split()
            current = words[0]
            for word in words[1:]:
                candidate = f"{current} {word}"
                if fonts[font].text_length(candidate, fontsize=size+bump) <= width:
                    current = candidate
                else:
                    text(x, y, current, size, font, color)
                    y += leading
                    current = word
            text(x, y, current, size, font, color)
            y += leading
        return y

    def badge(x, y, color, pale):
        dot(x, y, 13, pale)
        dot(x, y, 10, "#FFFFFF")
        agent(x-8.5, y-8.5, color, pale)

    def shoe(x, y, upper):
        upper_path = page.new_shape()
        upper_path.draw_polyline([(x,y+24), (x,y+5), (x+12,y+4), (x+17,y+10)])
        upper_path.draw_bezier((x+17,y+10), (x+19,y+13), (x+22,y+12), (x+26,y+6))
        upper_path.draw_bezier((x+26,y+6), (x+33,y+12), (x+40,y+17), (x+51,y+17))
        upper_path.draw_bezier((x+51,y+17), (x+61,y+17), (x+66,y+21), (x+66,y+25))
        upper_path.finish(width=1.0, color=rgb(BLUE), fill=rgb(upper), closePath=True)
        upper_path.commit()
        box(x-1, y+24, 68, 5, "#FFFFFF", BLUE, 2)
        for dx, dy in ((28,13),(33,16),(38,18)):
            line(x+dx-3,y+dy+1,x+dx+3,y+dy-1,BLUE)
        line(x+4,y+8,x+4,y+21,BLUE)

    def verifier_card(x, y, w, gate, name, result, summary, accent, pale):
        box(x, y, w, 55, "#FFFFFF", accent, 5)
        box(x+.5, y+.5, w-1, 18, pale, radius=4)
        badge(x+12, y+9, accent, pale)
        text(x+25, y+13, f"{gate}  {name}", 8.9, "Strong", accent)
        text(x+8, y+34, result, 10, "Mono", accent)
        text(x+8, y+47, summary, 8.3)

    box(1, 1, 244, 325, "#FFFEFA", LINE, 8)
    box(258, 1, 301, 325, "#FAFCFF", "#D2DCEB", 8)
    text(13, 23, "One shirt at half price", 13.1, "Headline")
    text(271, 23, "Inside the verifier exchange", 14.3, "Headline")
    line(13, 32, 233, 32, AMBER)
    line(271, 32, 546, 32, BLUE)

    box(13, 41, 220, 104, "#FFFFFF", "#DDD0BA", 5)
    text(21, 55, "GSM8K  ·  Test item 1294", 8.7, "Strong", AMBER)
    bottom = paragraph(21, 69, item["question"], 203, 8.6, "Question", leading=10.6)
    assert bottom <= 150, bottom

    box(13, 151, 220, 34, PALE_RED, radius=5)
    text(21, 164, "Solver discounts both T-shirts", 8.9, "Strong", RED)
    text(21, 177, "$4 + $4 + $24 = $32", 9.7, "Mono", RED)

    text(21, 201, "The shoes are 40% off the $40 price", 9, "Strong", BLUE)
    shoe(42, 208, "#C3D6F4")
    shoe(132, 208, "#DEE9FA")
    text(21, 254, "Shoes: $40 × 0.60 = $24", 8.8, "Mono", BLUE)
    line(22, 264, 224, 264)
    text(21, 279, "T-shirts: $8 + $4", 8.8, "Mono", BLUE)
    box(13, 287, 220, 27, PALE_GREEN, radius=5)
    text(21, 305, "$8 + $4 + $24 = $36", 10.4, "Mono", GREEN)

    box(271, 41, 272, 104, "#FFFFFF", "#ABBBD5", 5)
    box(272, 42, 270, 16, BLUE, radius=3)
    text(280, 54, "Shared prompt", 9.8, "Strong", "#FFFFFF")
    text(438, 53.5, "Qwen and Llama", 8, "Strong", "#FFFFFF")

    box(279, 63, 44, 12, PALE_AMBER, radius=2)
    text(284, 72, "SYSTEM", 7.6, "Strong", AMBER)
    text(330, 72, "Is the proposed solution incorrect?", 9, "Question")
    text(330, 84, "Work the problem yourself if needed.", 8.5, "Question")
    text(330, 96, "VERDICT: FAILURE or NO_FAILURE", 8.1, "Mono", BLUE)
    line(279, 101, 534, 101, "#DCE4EE")
    box(279, 107, 44, 12, PALE_BLUE, radius=2)
    text(284, 116, "USER", 7.6, "Strong", BLUE)
    text(330, 116, "“What is the total amount …?”", 9, "Question")

    prefix = "T-shirts: "
    assumption = "$4 × 2 = $8"
    size = 8.5
    assumption_x = 280 + fonts["Mono"].text_length(prefix, fontsize=size+.30)
    assumption_width = fonts["Mono"].text_length(assumption, fontsize=size+.30)
    box(assumption_x-2, 126, assumption_width+4, 14, "#F7D5A5", radius=2)
    text(280, 136, prefix+assumption+"; total $32.", size, "Mono", RED)
    route((233, 70), [((248, 70), (257, 109), (271, 109))], BLUE, dashed=False)
    route((233, 169), [((248, 169), (258, 133), (274, 133))], AMBER, dashed=False)

    # The controller sends the prompt, receives Qwen's reply, then reuses it for Llama.
    route((485, 145), [((485, 147), (485, 149), (485, 151))], BLUE, dashed=False)
    box(429, 152, 114, 41, PALE_BLUE, radius=6)
    badge(442, 164, BLUE, PALE_BLUE)
    text(454, 166, "Controller", 9.4, "Strong", BLUE)
    text(438, 181, "Keeps the input fixed", 8.1, color=BLUE)

    verifier_card(271, 164, 126, qwen_gate, "Qwen2.5-7B", "NO_FAILURE",
                  "Accepts the proposed $32.", RED, PALE_RED)
    route((429, 162), [((418, 154), (405, 155), (397, 171))], AMBER, dashed=False)
    route((397, 197), [((409, 204), (420, 200), (429, 182))], RED)
    text(399, 154, "Send", 7.3, "Strong", AMBER)
    text(399, 211, "Return", 7.3, "Strong", RED)

    verifier_card(412, 224, 131, llama_gate, "Llama-3.1-8B", "FAILURE",
                  "Flags the same answer.", GREEN, PALE_GREEN)
    route((450, 193), [((433, 203), (437, 216), (452, 224))], BLUE, dashed=False)
    text(458, 212, "Same prompt", 7.7, "Strong", BLUE)
    route((520, 224), [((541, 221), (547, 202), (529, 193))], GREEN)
    text(278, 239, "Why send a second call?", 8.9, "Question", BLUE)
    text(278, 253, "Qwen accepts $32. Llama", 8.3)
    text(278, 265, "rejects the same answer.", 8.3)

    route((543, 180), [((556, 178), (553, 190), (553, 210)),
                       ((553, 247), (556, 281), (543, 294))], GREEN)
    box(271, 286, 272, 28, GREEN, GREEN, 5)
    text(281, 304, "Reject $32", 10.8, "Mono", "#FFFFFF")
    text(374, 304, "OR fusion: one failure is enough.", 8.7, color="#FFFFFF")

    doc.subset_fonts()
    doc.save(output, deflate=True, garbage=4)
    doc.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).resolve().parents[1] / "figures/fig_worked_example.pdf",
    )
    parser.add_argument(
        "--font-dir", type=Path, default=Path("/System/Library/Fonts/Supplemental"),
        help="Directory containing Arial, Georgia and Courier New TrueType fonts",
    )
    args = parser.parse_args()
    build(args.output, args.font_dir)
