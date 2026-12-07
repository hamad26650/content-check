"""Build the project presentation from tracked evaluation artifacts.

Run from the repository root with: .venv/Scripts/python report/build_presentation.py
"""

from __future__ import annotations

import csv
import json
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "output"
PREVIEW = ROOT.parents[1] / "Screenshots" / "Presentation"
ASSETS = OUT / "presentation-assets"
W, H = 13.333, 7.5

ORANGE = "E8420F"
PRESSED = "B8330A"
BLACK = "0A0A0A"
WHITE = "FFFFFF"
GREY = "6B6B6B"
MID = "D9D9D9"
PALE = "F3F3F3"
FONT = "Arial"


def read_json(relative: str) -> dict[str, Any]:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def read_csv(relative: str) -> list[dict[str, str]]:
    with (ROOT / relative).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def color(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def rect(slide: Any, x: float, y: float, w: float, h: float, fill: str,
         line: str | None = None, line_width: float = 1.2,
         shape: Any = MSO_SHAPE.RECTANGLE) -> Any:
    item = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    item.fill.solid()
    item.fill.fore_color.rgb = color(fill)
    item.line.color.rgb = color(line or fill)
    item.line.width = Pt(line_width if line else 0)
    return item


def text(slide: Any, value: str, x: float, y: float, w: float, h: float,
         size: float = 18, fill: str = BLACK, bold: bool = False,
         align: Any = PP_ALIGN.LEFT, valign: Any = MSO_ANCHOR.TOP,
         margin: float = 0, font: str = FONT) -> Any:
    item = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = item.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = Inches(margin)
    frame.margin_top = frame.margin_bottom = Inches(margin)
    frame.vertical_anchor = valign
    for i, line in enumerate(value.split("\n")):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.alignment = align
        p.space_after = Pt(0)
        p.space_before = Pt(0)
        run = p.add_run()
        run.text = line
        run.font.name = font
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color(fill)
    return item


def line(slide: Any, x1: float, y1: float, x2: float, y2: float,
         fill: str = BLACK, width: float = 1.5) -> Any:
    item = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,
                                      Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    item.line.color.rgb = color(fill)
    item.line.width = Pt(width)
    return item


def picture(slide: Any, path: Path, x: float, y: float, w: float, h: float,
            contain: bool = True) -> Any:
    with Image.open(path) as source:
        iw, ih = source.size
    if contain:
        scale = min(w / iw, h / ih)
        w, h = iw * scale, ih * scale
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))


def notes(slide: Any, content: str) -> None:
    slide.notes_slide.notes_text_frame.text = content


def base(prs: Presentation, title: str, idx: int, section: str,
         dark: bool = False) -> Any:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = BLACK if dark else WHITE
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color(bg)
    fg = WHITE if dark else BLACK
    text(slide, f"{idx:02d}  /  {section.upper()}", .65, .35, 5, .24, 10,
         ORANGE, True)
    text(slide, title, .65, .77, 12.05, .7, 30, fg, True)
    rect(slide, .65, 1.58, .48, .07, ORANGE)
    line(slide, .65, 7.12, 12.68, 7.12, MID if dark else MID, .8)
    text(slide, "BEFORE YOU TRUST IT, CHECK IT.", .65, 7.19, 5, .18,
         8, GREY if not dark else MID, True)
    text(slide, f"{idx:02d} / 17", 11.73, 7.18, .95, .2, 9,
         GREY if not dark else MID, True, PP_ALIGN.RIGHT)
    return slide


def card(slide: Any, x: float, y: float, w: float, h: float, heading: str,
         body: str, accent: str = ORANGE, dark: bool = False,
         number: str | None = None) -> None:
    fg = WHITE if dark else BLACK
    bg = BLACK if dark else WHITE
    rect(slide, x, y, w, h, bg, BLACK if not dark else MID, 1.5)
    rect(slide, x, y, .09, h, accent)
    if number:
        text(slide, number, x + .28, y + .24, .5, .35, 20, accent, True)
        head_y = y + .86
    else:
        head_y = y + .25
    text(slide, heading, x + .28, head_y, w - .5, .48, 19, fg, True)
    text(slide, body, x + .28, head_y + .58, w - .5, h - (head_y - y) - .73,
         14, GREY if not dark else MID)


def metric_card(slide: Any, x: float, y: float, w: float, value: str,
                label: str, detail: str = "") -> None:
    rect(slide, x, y, w, 1.35, PALE, BLACK, 1.2)
    text(slide, value, x + .18, y + .16, w - .36, .57, 29, ORANGE, True)
    text(slide, label, x + .18, y + .77, w - .36, .26, 13, BLACK, True)
    if detail:
        text(slide, detail, x + .18, y + 1.06, w - .36, .2, 9, GREY)


def bar_chart(slide: Any, data: list[tuple[str, float]], x: float, y: float,
              w: float, h: float, max_value: float = 1.0,
              suffix: str = "", highlight: str | None = None,
              label_size: float = 13) -> None:
    """Draw a high-contrast horizontal chart from values loaded under results/."""
    n = max(1, len(data))
    row_h = h / n
    for i, (label, value) in enumerate(data):
        yy = y + i * row_h
        text(slide, label, x, yy + .03, w * .36, row_h - .05, label_size,
             BLACK, label == highlight, valign=MSO_ANCHOR.MIDDLE)
        bx = x + w * .39
        bw = w * .48
        rect(slide, bx, yy + row_h * .28, bw, row_h * .42, PALE)
        ratio = max(0, min(1, value / max_value))
        rect(slide, bx, yy + row_h * .28, bw * ratio, row_h * .42,
             ORANGE if label == highlight else BLACK)
        text(slide, f"{value:.3f}{suffix}", bx + bw + .10, yy + .03,
             w * .13, row_h - .05, label_size, BLACK, True,
             valign=MSO_ANCHOR.MIDDLE)


def flow_node(slide: Any, x: float, y: float, w: float, title: str,
              subtitle: str, accent: bool = False) -> None:
    rect(slide, x, y, w, 1.18, ORANGE if accent else WHITE, BLACK, 1.6)
    fill = WHITE if accent else BLACK
    text(slide, title, x + .14, y + .20, w - .28, .34, 15, fill, True,
         PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    text(slide, subtitle, x + .12, y + .62, w - .24, .35, 10,
         WHITE if accent else GREY, False, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)


def short_metric_sources() -> dict[str, Any]:
    nlp = read_json("results/metrics/nlp_metrics.json")["selected_model"]["calibrated_metrics"]
    url = read_json("results/metrics/url_metrics.json")["selected"]
    image = read_json("results/metrics/image_metrics.json")
    e2e = read_json("results/metrics/e2e_metrics.json")
    ocr = read_json("results/metrics/screenshot_pipeline_metrics.json")
    fusion = read_json("results/metrics/risk_fusion_metrics.json")
    per_generator = read_csv("results/tables/image_per_generator.csv")
    seen_f1 = float(image["in_distribution"]["f1"])
    held_f1 = float(image["cross_generator"]["f1"])
    return {
        "nlp": nlp, "url": url, "image": image, "seen_f1": seen_f1,
        "held_f1": held_f1, "e2e": e2e, "ocr": ocr, "fusion": fusion,
        "generators": per_generator,
    }


def make_deck() -> Presentation:
    m = short_metric_sources()
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    prs.core_properties.title = "Digital Content Authenticity & Scam Detection Platform"
    prs.core_properties.subject = "Ten-minute project presentation"
    prs.core_properties.author = "[Student Name]"
    prs.core_properties.keywords = "multimodal, scam detection, explainable AI, project evaluation"

    # 1 — Title
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = color(BLACK)
    rect(s, 0, 0, .22, H, ORANGE)
    text(s, "PROJECT PRESENTATION  /  2026", .85, .58, 6, .3, 12, ORANGE, True)
    text(s, "DIGITAL CONTENT\nAUTHENTICITY &\nSCAM DETECTION", .85, 1.35, 7.8, 2.7,
         34, WHITE, True)
    text(s, "Before You Trust It, Check It.", .88, 4.35, 8.5, .55,
         26, ORANGE, True)
    text(s, "Local, explainable risk screening for messages, links, images and screenshots.",
         .9, 5.05, 7.5, .65, 17, WHITE)
    rect(s, 9.75, 1.25, 2.55, 4.4, WHITE, WHITE, 1.5)
    text(s, "RISK\nREVIEW", 10.08, 1.65, 1.9, .8, 22, BLACK, True)
    for j, (label, col, barw) in enumerate((("TEXT", BLACK, 1.9), ("LINK", ORANGE, 1.55),
                                            ("IMAGE", BLACK, 1.25), ("SCREENSHOT", PRESSED, 1.8))):
        yy = 2.85 + j * .54
        text(s, label, 10.08, yy, 1.0, .24, 9, GREY, True)
        rect(s, 10.08, yy + .24, barw, .11, col)
    text(s, "[Student Name]  ·  [Student ID]", .9, 6.58, 6.5, .3,
         14, MID, True)
    text(s, "[University]  ·  [Semester-Year]", .9, 6.91, 6.5, .2,
         10, GREY)
    notes(s, """[0:00–0:25] Good morning. This project is a local multimodal screening platform for suspicious digital content. Its central idea is simple: a message, a link, and an image can each carry different clues, so we bring those checks into one review flow. The system provides estimates and explanations to support a person's next step. It does not certify authenticity or replace judgment. The team details are placeholders for completion.""")

    # 2 — Problem and motivation
    s = base(prs, "One risky message rarely arrives alone.", 2, "Problem")
    text(s, "People receive a story, a destination and an image in the same moment.",
         .8, 2.0, 5.0, 1.5, 25, BLACK, True)
    text(s, "If each clue is checked in a separate tool, context gets fragmented and uncertainty is easy to miss.",
         .8, 3.75, 4.8, 1.05, 17, GREY)
    rect(s, 6.2, 2.0, 5.65, 3.7, PALE, BLACK, 1.5)
    text(s, "ONE FORWARDED SCREENSHOT", 6.55, 2.32, 4.9, .32, 14, BLACK, True)
    for i, (label, val) in enumerate((("MESSAGE", "urgent account action"),
                                     ("LINK", "look-alike domain"),
                                     ("IMAGE", "unverified product claim"))):
        yy = 2.98 + i * .75
        rect(s, 6.58, yy, 1.36, .43, ORANGE if i == 0 else BLACK)
        text(s, label, 6.65, yy + .08, 1.22, .25, 10, WHITE, True,
             PP_ALIGN.CENTER)
        text(s, val, 8.22, yy + .04, 3.15, .32, 17, BLACK, True)
    text(s, "CONNECTED CLUES  →  ONE REVIEW", 6.58, 5.29, 4.9, .24,
         12, PRESSED, True)
    notes(s, """[0:25–1:00] The motivating scenario is a forwarded screenshot. It may contain an urgent message, a destination that resembles a trusted brand, and an image used as evidence. A person has to move among separate checks and remember which facts came from where. That fragmented workflow is the problem this project addresses. We want the user to see the separate signals together while keeping each signal's source visible.""")

    # 3 — Objectives
    s = base(prs, "Build one careful review flow.", 3, "Objectives")
    objectives = [
        ("01", "Accept mixed evidence", "Text, email, URL, image or screenshot."),
        ("02", "Run specialist checks", "Use a dedicated local model or extractor."),
        ("03", "Explain the output", "Show factors, uncertainty and next steps."),
    ]
    for i, (n, h, b) in enumerate(objectives):
        card(s, .8 + i * 4.08, 2.15, 3.72, 2.42, h, b, number=n)
    text(s, "Goal: make review clearer without turning a score into a verdict.",
         .9, 5.35, 11.1, .5, 21, BLACK, True)
    notes(s, """[1:00–1:30] We organized the objective around three practical outcomes. First, the same interface should accept the evidence people already have, including combinations of input types. Second, each input should be routed to an appropriate specialist component instead of using one classifier for everything. Third, the result should explain what contributed, state what was not assessed, and recommend independent verification. That final distinction matters: the score is a prompt to review, not a verdict.""")

    # 4 — Existing solutions / gap
    s = base(prs, "Point checks leave mixed context fragmented.", 4, "Need and gap")
    card(s, .85, 2.15, 4.7, 2.55, "SINGLE-PURPOSE CHECKS",
         "Separate tools may inspect a message, link or image one at a time.",
         accent=BLACK)
    text(s, "→", 5.83, 2.95, 1.1, .8, 42, ORANGE, True, PP_ALIGN.CENTER)
    card(s, 7.05, 2.15, 5.05, 2.55, "PROJECT GAP",
         "A mixed screenshot needs extraction, specialist checks and one explainable review.",
         accent=ORANGE)
    text(s, "Design response: connect modules while keeping evidence and limits visible.",
         .95, 5.45, 11.4, .48, 20, BLACK, True)
    notes(s, """[1:30–2:05] This is a design gap framed by our target workflow, rather than a claim that every existing product behaves identically. Many checks are organized around one artifact. When a user has a mixed screenshot, the content must be extracted and manually stitched across tools. Our response is to connect existing specialist analyses, then show which module produced each signal and where uncertainty remains.""")

    # 5 — Solution overview
    s = base(prs, "Six ways in. One evidence-led review.", 5, "Solution")
    input_labels = ["MESSAGE", "EMAIL", "URL", "IMAGE", "SCREENSHOT", "MIXED INPUT"]
    for i, label in enumerate(input_labels):
        x = .85 + i * 2.04
        rect(s, x, 2.35, 1.76, .65, ORANGE if i == 5 else PALE, BLACK, 1.2)
        text(s, label, x + .05, 2.55, 1.66, .2, 10,
             WHITE if i == 5 else BLACK, True, PP_ALIGN.CENTER)
    line(s, 1.72, 3.02, 1.72, 3.6, BLACK, 2)
    line(s, 11.52, 3.02, 11.52, 3.6, BLACK, 2)
    rect(s, 1.72, 3.6, 9.8, .11, ORANGE)
    flow_node(s, 1.0, 4.15, 2.45, "EXTRACT", "OCR · URL · entities")
    flow_node(s, 4.13, 4.15, 2.45, "ANALYZE", "Text · URL · image")
    flow_node(s, 7.27, 4.15, 2.45, "COMBINE", "Risk rules · evidence", True)
    flow_node(s, 10.08, 4.15, 2.25, "REVIEW", "Factors · advice")
    text(s, "Local processing by default  •  Save is opt-in", .95, 6.08, 10, .32,
         16, GREY, True)
    notes(s, """[2:05–2:40] The user can start with a message, email, URL, image, screenshot, or a combined submission. Screenshot extraction can expose text and links before the relevant checks run. Each specialist component returns its own result, and the risk layer combines available signals. The interface keeps the module details, recommendations, and limitations attached to the final review. Processing is local in this project setup, and history saving is explicitly opt-in.""")

    # 6 — Architecture
    s = base(prs, "A modular pipeline makes each signal inspectable.", 6, "Architecture")
    nodes = [("INPUTS", "Text · URL\nImage · screenshot"),
             ("EXTRACT", "OCR · URL parse\nEntity masking"),
             ("MODELS", "NLP · URL\nImage · indicators"),
             ("FUSION", "Configured rules\nFactors · confidence"),
             ("API + UI", "FastAPI\nReact review")]
    xs = [.72, 3.22, 5.72, 8.22, 10.72]
    for i, (head, body) in enumerate(nodes):
        flow_node(s, xs[i], 2.75, 1.9, head, body, accent=(i == 3))
        if i < len(nodes) - 1:
            line(s, xs[i] + 1.92, 3.34, xs[i + 1] - .13, 3.34, ORANGE, 2.2)
    text(s, "Upload bytes stay in memory or temporary handling; history is stored only after Save.",
         .9, 5.05, 11.2, .65, 18, BLACK, True)
    notes(s, """[2:40–3:15] Architecturally, requests arrive through the web interface and FastAPI. Inputs can be parsed directly or passed through screenshot extraction. Text, URL, and image models remain separate, while visual manipulation checks are explicitly heuristic. The risk layer receives only available module outputs, orders contributing factors, and applies the configured combination rules. The API returns structured results for the interface to display. This separation helps testing and makes module failures easier to identify.""")

    # 7 — NLP and URL
    s = base(prs, "Language and link checks answer different questions.", 7, "Modules / text + URL")
    card(s, .82, 2.0, 5.68, 3.4, "MESSAGE / EMAIL",
         "Word + character TF–IDF with calibrated Linear SVM.\n\nHighlights suspicious spans and estimates scam category.",
         accent=ORANGE)
    metric_card(s, 1.1, 5.65, 2.5, f"{m['nlp']['f1_macro']:.1%}", "MESSAGE MACRO-F1",
                f"test n = {read_json('results/metrics/nlp_metrics.json')['data']['test_rows']:,}")
    card(s, 6.82, 2.0, 5.68, 3.4, "URL",
         "XGBoost over 25 lexical and structural features.\n\nNo DNS lookup, redirect following or live page fetch.",
         accent=BLACK)
    metric_card(s, 7.1, 5.65, 2.5, f"{m['url']['f1']:.1%}", "DOMAIN-HELD-OUT F1",
                f"test n = {m['url']['test_rows']:,}")
    text(s, "Measured on different datasets and split designs.", 9.85, 5.98, 2.3, .6,
         10, GREY)
    notes(s, """[3:15–3:55] The language model uses combined word and character TF–IDF features with a Linear SVM. On its held-out test set of 4,332 messages, macro-F1 was 98.3 percent after calibration. Suspicious phrase spans and local token attributions provide review context, while category labels are rule-assisted. The URL model uses 25 lexical and structural features with XGBoost. Its domain-grouped 54,924-row test achieved F1 of 94.1 percent. It does not open links or inspect current site content. These numbers are specific to different prepared datasets and should not be compared as if the tasks were identical.""")

    # 8 — Image, OCR, forensics
    s = base(prs, "Media checks combine learned and heuristic signals.", 8, "Modules / media")
    card(s, .82, 2.0, 3.78, 2.55, "IMAGE MODEL",
         "EfficientNet-B0 estimates AI-image likelihood; Grad-CAM is a saliency view.",
         accent=ORANGE)
    card(s, 4.78, 2.0, 3.78, 2.55, "SCREENSHOT OCR",
         "RapidOCR extracts visible text; URL patterns and entities are parsed or masked.",
         accent=BLACK)
    card(s, 8.75, 2.0, 3.78, 2.55, "MANIPULATION CUES",
         "ELA, noise variation and keypoint matches are indicators, not a trained classifier.",
         accent=PRESSED)
    img_path = ROOT / "results" / "figures" / "image_gradcam_example_01.png"
    picture(s, img_path, .92, 4.88, 2.5, 1.55)
    text(s, f"SEEN GENERATORS  {m['seen_f1']:.1%} F1", 3.68, 5.03, 2.65, .38,
         12, BLACK, True)
    text(s, f"UNSEEN MIDJOURNEY  {m['held_f1']:.1%} F1", 6.38, 5.03, 3.1, .38,
         12, ORANGE, True)
    text(s, "24 synthetic screenshot fixtures; OCR degrades sharply under blur.",
         3.68, 5.55, 7.65, .42, 15, GREY)
    notes(s, """[3:55–4:35] The image detector estimates whether an image resembles the AI examples in the prepared dataset. Its saliency overlay helps show where the network responds, but it is not a causal explanation. Screenshot text is extracted with RapidOCR on this CPU host, and URLs or selected entities are parsed from that text. The manipulation module reports ELA, noise, and keypoint indicators only; there is no learned forensic classifier. The image detector's large drop on an unseen generator is important, and screenshot OCR is fragile on blurred content.""")

    # 9 — Risk engine
    s = base(prs, "The combined score summarizes available module risk.", 9, "Risk engine")
    labels = [("MESSAGE", .82), ("URL", .68), ("IMAGE", .41), ("SCREENSHOT", .56)]
    for i, (label, v) in enumerate(labels):
        yy = 2.02 + i * .8
        text(s, label, .92, yy, 1.8, .3, 13, BLACK, True)
        rect(s, 2.63, yy + .03, 3.7, .25, PALE)
        rect(s, 2.63, yy + .03, 3.7 * v, .25, ORANGE if i == 0 else BLACK)
    text(s, "MAXIMUM", 6.85, 2.25, 2.0, .35, 15, PRESSED, True)
    line(s, 8.75, 2.44, 9.35, 2.44, ORANGE, 2)
    rect(s, 9.55, 1.97, 2.44, 1.0, BLACK, BLACK)
    text(s, "OVERALL\nRISK", 9.72, 2.13, 2.1, .65, 16, WHITE, True,
         PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    text(s, "Maximum fusion selected from 24 constructed scenarios", .92, 5.35,
         7.2, .34, 17, BLACK, True)
    text(s, f"Exploratory macro-F1: {m['fusion']['comparison'][2]['macro_f1']:.3f}  ·  not independent validation",
         .92, 5.82, 9.6, .35, 14, GREY)
    notes(s, """[4:35–5:05] The fusion layer uses the maximum of available module risks with explicit floors or boosts for selected high-risk signals. It also records which modules contributed, so the user can inspect the components instead of seeing only one number. Maximum fusion was selected over alternatives using a 24-scenario constructed experiment. Its macro-F1 was about 0.795 on that small set. Treat that as exploratory engineering evidence, not an independent validation of production risk calibration.""")

    # 10 — Live demo
    s = base(prs, "Live demo: trace one result back to its evidence.", 10, "Demo")
    demo_path = ROOT / "docs" / "screenshots" / "qa" / "1920x1080-demo.png"
    rect(s, .78, 1.9, 7.95, 4.75, PALE, BLACK, 1.5)
    picture(s, demo_path, .86, 1.98, 7.79, 4.58)
    text(s, "DEMO FLOW", 9.15, 2.1, 2.8, .35, 14, ORANGE, True)
    for i, content in enumerate(("Open Demo", "Choose a synthetic sample", "Review score + factors", "Check uncertainty")):
        yy = 2.75 + i * .7
        rect(s, 9.15, yy, .42, .42, ORANGE if i == 0 else BLACK)
        text(s, str(i + 1), 9.15, yy + .06, .42, .28, 13, WHITE, True,
             PP_ALIGN.CENTER)
        text(s, content, 9.75, yy + .05, 2.55, .48, 14, BLACK, True)
    text(s, "Screenshots are saved in Screenshots/QA/.", .95, 6.63,
         7.5, .22, 9, GREY)
    notes(s, """[5:05–5:35] For the live walkthrough, open the Demo page and choose one of the prepared synthetic examples. Follow the request through to the result view. I would first point to the overall risk and then open the contributing module cards, asking what evidence is visible and what remains unassessed. The presenter should use the local project server and avoid uploading personal messages during a public demonstration. This slide uses the saved Demo-page capture; it is a visual aid rather than a live session.""")

    # 11 — Key results
    s = base(prs, "Strong component scores; integration remains harder.", 11, "Results")
    text(s, "HELD-OUT COMPONENT METRICS", .9, 1.95, 5.2, .28, 12, GREY, True)
    values = [("Message · macro-F1", float(m["nlp"]["f1_macro"])),
              ("URL · F1", float(m["url"]["f1"])),
              ("Image · seen-generator F1", m["seen_f1"]),
              ("Image · unseen-generator F1", m["held_f1"])]
    bar_chart(s, values, .92, 2.4, 7.4, 3.0, label_size=12)
    metric_card(s, 9.0, 2.25, 2.85, f"{m['e2e']['accuracy']:.1%}", "E2E ACCURACY",
                f"{m['e2e']['completed_cases']} constructed cases")
    metric_card(s, 9.0, 3.92, 2.85, f"{m['e2e']['macro_f1']:.3f}", "E2E MACRO-F1",
                "Overall risk level")
    text(s, "Source: results/metrics/*.json  |  Different test sets; not directly comparable.",
         .95, 6.25, 10.8, .33, 13, GREY, True)
    notes(s, """[5:35–6:25] These are measured results loaded from the tracked evaluation artifacts. The calibrated message detector achieved 98.3 percent macro-F1 on 4,332 held-out rows. The URL model achieved 94.1 percent F1 on a 54,924-row domain-held-out test set. The image model achieved 90.9 percent F1 on seen generators but 57.7 percent on the held-out Midjourney evaluation. At the full API level, 64 constructed scenarios achieved 64.1 percent accuracy and 0.636 macro-F1. Component scores and integration scores use different tasks and samples, so they should not be ranked directly. The end-to-end set is a scenario check, not a population benchmark.""")

    # 12 — Cross-generator finding
    s = base(prs, "The generalization gap is the clearest finding.", 12, "Generalization")
    generator_rows = m["generators"]
    gens = [(r["generator"], float(r["f1"])) for r in generator_rows]
    bar_chart(s, gens, .95, 2.15, 7.4, 3.6, label_size=15,
              highlight="Midjourney")
    rect(s, 9.12, 2.2, 2.65, 1.56, BLACK)
    text(s, f"−{m['seen_f1'] - m['held_f1']:.3f}", 9.35, 2.4, 2.2, .72,
         34, ORANGE, True, PP_ALIGN.CENTER)
    text(s, "F1 POINT GAP", 9.38, 3.17, 2.1, .28, 12, WHITE, True,
         PP_ALIGN.CENTER)
    text(s, "Selected by validation PR-AUC before held-out testing.",
         9.05, 4.15, 3.0, .9, 14, BLACK, True)
    text(s, "Source: results/tables/image_per_generator.csv  |  600-image test: 300 Midjourney + 300 real.", .95,
         6.12, 8.8, .3, 13, GREY)
    notes(s, """[6:25–7:15] This is the central research finding. The image model was selected using validation PR-AUC, before test evaluation. The per-generator results show good performance on the generators present during training and much lower performance on Midjourney, which was held out. Across the balanced 600-image cross-generator set, F1 fell to 0.577, and ROC-AUC was only 0.608. The roughly 0.332 F1 gap warns us that an AI-image detector can learn generator-specific cues. It should not be presented as a general authenticity test.""")

    # 13 — Explainability
    s = base(prs, "Explanations show signals, not certainty.", 13, "Explainability")
    expl = [("TEXT", "Highlighted phrases\nLIME token attribution"),
            ("URL", "SHAP factors\nReadable structural cues"),
            ("IMAGE", "Grad-CAM overlay\nQualitative saliency")]
    for i, (head, body) in enumerate(expl):
        x = .85 + i * 4.12
        rect(s, x, 2.2, 3.75, 1.65, PALE, BLACK, 1.3)
        rect(s, x, 2.2, 3.75, .11, ORANGE if i == 0 else BLACK)
        text(s, head, x + .2, 2.48, 3.3, .3, 16, BLACK, True)
        text(s, body, x + .2, 2.97, 3.3, .62, 16, GREY)
    source = Image.open(ROOT / "docs" / "screenshots" / "results-desktop.png").convert("RGB")
    ASSETS.mkdir(parents=True, exist_ok=True)
    img = ASSETS / "results-overview.png"
    source.crop((0, 0, source.width, min(source.height, 700))).save(img)
    picture(s, img, .95, 4.18, 7.95, 2.78)
    text(s, "Local explanations can be incomplete, unstable or non-causal.", 9.1,
         4.68, 2.9, 1.0, 18, BLACK, True)
    notes(s, """[7:15–7:45] Explanations use different methods because the underlying signals differ. Text displays suspicious phrase spans and LIME token attribution. URL analysis translates local SHAP contributions into readable factors. Image analysis can show Grad-CAM saliency. These tools make a prediction easier to question, but none proves causality. A highlighted word is not necessarily why a person wrote a message; a saliency patch does not identify a fake region. We show explanations as evidence for review, not as proof.""")

    # 14 — Limits and ethics
    s = base(prs, "Use as triage, never as a final verdict.", 14, "Limits + ethics")
    limitations = [
        ("GENERALIZATION", "Unseen Midjourney image F1: 0.577."),
        ("OCR QUALITY", "Blur sharply increases text error."),
        ("FORENSICS", "Heuristic indicators; no accuracy claim."),
        ("HUMAN IMPACT", "No automated blocking or accusations."),
    ]
    for i, (head, body) in enumerate(limitations):
        yy = 1.95 + i * 1.02
        rect(s, .9, yy, .12, .63, ORANGE if i < 2 else BLACK)
        text(s, head, 1.25, yy + .02, 2.1, .26, 12, GREY, True)
        text(s, body, 3.55, yy - .01, 8.15, .45, 18, BLACK, True)
    rect(s, .9, 6.2, 11.45, .48, BLACK)
    text(s, "AI-assisted risk assessment - not legal or forensic certification.",
         1.12, 6.27, 10.95, .34, 14, WHITE, True, PP_ALIGN.CENTER)
    notes(s, """[7:45–8:25] Ethical use requires describing uncertainty and protecting people from overconfident decisions. The unseen-generator result is weak, screenshot OCR becomes unreliable under blur, and the image-manipulation indicators were not validated as a classifier. The text dataset includes rule-assisted categories, and the integration evaluation is constructed and small. The appropriate use is careful triage and independent verification. The system should not automatically block accounts, label a person a fraudster, or produce legal or forensic conclusions.""")

    # 15 — Entrepreneurship
    s = base(prs, "A practical product starts with a narrow promise.", 15, "Entrepreneurship")
    card(s, .88, 2.12, 3.72, 2.45, "WHO",
         "People checking suspicious messages; support and trust teams reviewing reports.",
         accent=ORANGE)
    card(s, 4.82, 2.12, 3.72, 2.45, "WHAT",
         "A local-first review interface that joins content types and shows evidence.",
         accent=BLACK)
    card(s, 8.76, 2.12, 3.72, 2.45, "HOW TO TEST",
         "Pilot with consent, measure false alarms, and learn what users trust.",
         accent=PRESSED)
    text(s, "Possible path: free personal checks  →  paid team workflow / API", .98,
         5.4, 11.2, .45, 19, BLACK, True)
    text(s, "Commercial model is a hypothesis; product readiness is not established.",
         .98, 6.06, 11.1, .3, 13, GREY)
    notes(s, """[8:25–8:55] A plausible first audience is people reviewing suspicious content and teams that handle reported messages. The product differentiator is the joined workflow and local processing option, not a promise of perfect detection. A business model could begin with free individual checks and later offer team workflows or an API, but this is a hypothesis. Before commercialization, we would need consent-based user research, false-alarm tolerance data, external benchmarking, privacy review, and clearer operational support.""")

    # 16 — Future and conclusion
    s = base(prs, "Next: measure the systems people actually encounter.", 16, "Next steps", dark=True)
    for i, (head, body) in enumerate((
            ("01  DATA", "More generators; time-held-out URLs; broader languages."),
            ("02  QUALITY", "Realistic screenshot capture and OCR robustness."),
            ("03  PEOPLE", "Consent-based usability study and independent review."))):
        card(s, .9 + i * 4.1, 2.22, 3.7, 1.9, head, body,
             accent=ORANGE if i == 0 else MID, dark=True)
    text(s, "Conclusion", .95, 5.0, 1.9, .28, 13, ORANGE, True)
    text(s, "A useful warning explains its evidence—and its limits.", .95, 5.42,
         11.1, .72, 27, WHITE, True)
    notes(s, """[8:55–9:35] The next stage should improve external validity before adding more features. We need more diverse image generators, time-held-out phishing URLs, realistic and consented screenshot samples, and robust OCR across languages and quality conditions. A usability study should measure whether explanations help users choose safe actions, and an independent review should examine security and calibration. The conclusion is that a unified workflow can make review more understandable, but usefulness depends on making evidence and limitations visible.""")

    # 17 — Thank you
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = color(ORANGE)
    rect(s, 0, 0, .22, H, BLACK)
    text(s, "THANK YOU", .95, 1.15, 6.9, .62, 20, BLACK, True)
    text(s, "Before You Trust It,\nCheck It.", .95, 2.02, 9.9, 1.75,
         39, WHITE, True)
    rect(s, .98, 4.45, 2.35, .08, BLACK)
    text(s, "Questions?", .98, 4.9, 5.1, .55, 25, BLACK, True)
    text(s, "[Student Name]  ·  [Student ID]  ·  [University]", .98, 6.25,
         8.0, .32, 14, BLACK, True)
    text(s, "[Semester-Year]", .98, 6.64, 5.0, .24, 11, BLACK)
    notes(s, """[9:35–10:00] Thank you for listening. The key takeaway is not that a model can tell us what to trust. It is that users deserve a clearer way to inspect the signals, understand uncertainty, and verify important claims through a separate trusted channel. I welcome your questions.""")

    return prs


def preview_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "arialbd.ttf" if bold else "arial.ttf"
    path = Path("C:/Windows/Fonts") / name
    if path.exists():
        return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def rgb(hex_color: str) -> tuple[int, int, int]:
    return tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))


def render_previews(prs: Presentation) -> None:
    """Rasterize slide geometry, embedded pictures, and text for visual QA.

    This local preview path uses the exact PowerPoint shape positions. It is a
    project-side raster renderer and does not claim to replace Office rendering.
    """
    PREVIEW.mkdir(parents=True, exist_ok=True)
    clipped: list[str] = []
    sx, sy = 1600 / (W * 914400), 900 / (H * 914400)
    for index, slide in enumerate(prs.slides, 1):
        bg = WHITE
        try:
            bg = str(slide.background.fill.fore_color.rgb)
        except (AttributeError, TypeError):
            pass
        canvas = Image.new("RGB", (1600, 900), rgb(bg))
        draw = ImageDraw.Draw(canvas)
        for shp in slide.shapes:
            x, y = shp.left * sx, shp.top * sy
            w, h = shp.width * sx, shp.height * sy
            if shp.shape_type == 13:  # picture
                im = Image.open(BytesIO(shp.image.blob)).convert("RGB")
                im.thumbnail((max(1, int(w)), max(1, int(h))), Image.Resampling.LANCZOS)
                canvas.paste(im, (int(x), int(y)))
                draw = ImageDraw.Draw(canvas)
                continue
            if shp.shape_type == 9:  # line/connector
                try:
                    col = str(shp.line.color.rgb)
                except (AttributeError, TypeError):
                    col = BLACK
                draw.line((x, y, x + w, y + h), fill=rgb(col), width=2)
                continue
            if shp.shape_type not in (1, 17):
                continue
            try:
                fill = str(shp.fill.fore_color.rgb)
            except (AttributeError, TypeError):
                fill = WHITE
            try:
                edge = str(shp.line.color.rgb)
            except (AttributeError, TypeError):
                edge = fill
            if shp.shape_type == 1:
                draw.rectangle((x, y, x + w, y + h), fill=rgb(fill),
                               outline=rgb(edge), width=max(1, int(shp.line.width.pt / 1.4)) if shp.line.width else 1)
            if not shp.has_text_frame:
                continue
            tf = shp.text_frame
            left = x + tf.margin_left * sx
            top = y + tf.margin_top * sy
            max_w = max(1, w - (tf.margin_left + tf.margin_right) * sx)
            max_h = max(1, h - (tf.margin_top + tf.margin_bottom) * sy)
            cursor_y = top
            for para in tf.paragraphs:
                if not para.text:
                    cursor_y += 2
                    continue
                run = para.runs[0] if para.runs else None
                size = int((run.font.size.pt if run and run.font.size else 12) * 900 / 72 / 7.5)
                bold = bool(run.font.bold) if run else False
                try:
                    fcol = str(run.font.color.rgb) if run and run.font.color.type else BLACK
                except (AttributeError, TypeError):
                    fcol = BLACK
                font = preview_font(max(8, size), bold)
                words = para.text.split()
                lines: list[str] = []
                current = ""
                for word in words:
                    trial = f"{current} {word}".strip()
                    if current and draw.textlength(trial, font=font) > max_w:
                        lines.append(current)
                        current = word
                    else:
                        current = trial
                if current:
                    lines.append(current)
                line_h = max(10, int(size * 1.3))
                for out_line in lines:
                    if cursor_y + line_h > top + max_h:
                        clipped.append(f"slide {index}, text: {para.text[:70]}")
                        break
                    if para.alignment == PP_ALIGN.CENTER:
                        xx = left + max(0, (max_w - draw.textlength(out_line, font=font)) / 2)
                    elif para.alignment == PP_ALIGN.RIGHT:
                        xx = left + max(0, max_w - draw.textlength(out_line, font=font))
                    else:
                        xx = left
                    draw.text((xx, cursor_y), out_line, font=font, fill=rgb(fcol))
                    cursor_y += line_h
        canvas.save(PREVIEW / f"slide-{index:02d}.png", optimize=True)
    files = sorted(PREVIEW.glob("slide-*.png"))
    thumb_w, thumb_h, gap, label_h, columns = 480, 270, 16, 26, 3
    rows = (len(files) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * (thumb_w + gap) + gap,
                               rows * (thumb_h + label_h + gap) + gap), rgb(MID))
    draw = ImageDraw.Draw(sheet)
    for i, path in enumerate(files):
        x = gap + (i % columns) * (thumb_w + gap)
        y = gap + (i // columns) * (thumb_h + label_h + gap)
        thumb = Image.open(path).convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (x, y))
        draw.text((x + 4, y + thumb_h + 3), f"Slide {i + 1:02d}",
                  font=preview_font(16, True), fill=rgb(BLACK))
    sheet.save(PREVIEW / "contact-sheet.png", optimize=True)
    if clipped:
        print("Preview text overflow candidates:")
        print("\n".join(clipped))


def validate(prs: Presentation) -> None:
    if len(prs.slides) != 17:
        raise ValueError(f"Expected 17 slides; built {len(prs.slides)}")
    max_w, max_h = prs.slide_width, prs.slide_height
    for number, slide in enumerate(prs.slides, 1):
        if not slide.notes_slide.notes_text_frame.text.strip():
            raise ValueError(f"Slide {number} is missing speaker notes")
        for shp in slide.shapes:
            if shp.left < 0 or shp.top < 0 or shp.left + shp.width > max_w + 1000 or shp.top + shp.height > max_h + 1000:
                raise ValueError(f"Slide {number}: shape extends beyond slide bounds")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prs = make_deck()
    validate(prs)
    out_path = OUT / "Presentation.pptx"
    prs.save(out_path)
    render_previews(prs)
    print(f"Built {out_path} with {len(prs.slides)} slides and speaker notes.")
    print(f"Slide previews: {PREVIEW}")


if __name__ == "__main__":
    main()
