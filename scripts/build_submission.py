"""Build the editable pitch deck, matching PDF slides and three-page final report.

Run with Python plus python-pptx, reportlab, Pillow and PyMuPDF installed.
Figures come from a saved local API snapshot and the repository evaluation reports.
"""
from __future__ import annotations

import json
from pathlib import Path
from urllib.request import urlopen

from PIL import Image, ImageOps, ImageDraw
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Pt
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader, simpleSplit
import pymupdf as fitz

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverables"
ASSETS = OUT / "assets"
FOREST, GREEN, LIME = "0B3529", "08764B", "CBE6AD"
CREAM, WHITE, INK, MUTED = "F4F5EF", "FFFFFF", "153D31", "5E7167"
PALE, LINE, GOLD = "E4EEDC", "D5DFD2", "EAC77C"
FONT = "Segoe UI"
FONT_DIR = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("Body", str(FONT_DIR / "segoeui.ttf")))
pdfmetrics.registerFont(TTFont("Bold", str(FONT_DIR / "seguisb.ttf")))


def rgb(value):
    return tuple(int(value[i:i+2], 16) / 255 for i in (0, 2, 4))


class Page:
    """One top-left-coordinate drawing API for native PPTX and vector PDF."""
    def __init__(self, pdf, width=960, height=540, slide=None, bg=CREAM):
        self.pdf, self.w, self.h, self.slide = pdf, width, height, slide
        self.bounds = []
        self.rect(0, 0, width, height, bg)

    def rect(self, x, y, w, h, fill, radius=0, stroke=None):
        c = self.pdf
        c.setFillColorRGB(*rgb(fill))
        c.setStrokeColorRGB(*rgb(stroke or fill))
        c.setLineWidth(.7)
        c.roundRect(x, self.h-y-h, w, h, radius, fill=1, stroke=int(bool(stroke)))
        if self.slide is not None:
            kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
            sh = self.slide.shapes.add_shape(kind, Pt(x), Pt(y), Pt(w), Pt(h))
            if radius:
                sh.adjustments[0] = min(.5, radius / min(w, h))
            sh.fill.solid()
            sh.fill.fore_color.rgb = RGBColor.from_string(fill)
            if stroke:
                sh.line.color.rgb = RGBColor.from_string(stroke)
                sh.line.width = Pt(.7)
            else:
                sh.line.fill.background()

    def circle(self, x, y, d, fill):
        self.pdf.setFillColorRGB(*rgb(fill))
        self.pdf.circle(x+d/2, self.h-y-d/2, d/2, fill=1, stroke=0)
        if self.slide is not None:
            sh = self.slide.shapes.add_shape(MSO_SHAPE.OVAL, Pt(x), Pt(y), Pt(d), Pt(d))
            sh.fill.solid()
            sh.fill.fore_color.rgb = RGBColor.from_string(fill)
            sh.line.fill.background()

    def text(self, text, x, y, w, size=16, color=INK, bold=False, leading=None):
        leading = leading or size * 1.27
        face = "Bold" if bold else "Body"
        lines = []
        for paragraph in str(text).split("\n"):
            lines.extend(simpleSplit(paragraph, face, size, w) or [""])
        h = len(lines) * leading + 3
        self.bounds.append((x, y, w, h, str(text)[:60]))
        c = self.pdf
        c.setFillColorRGB(*rgb(color))
        c.setFont(face, size)
        for i, line in enumerate(lines):
            c.drawString(x, self.h-y-size-i*leading, line)
        if self.slide is not None:
            box = self.slide.shapes.add_textbox(Pt(x), Pt(y), Pt(w+3), Pt(h+3))
            tf = box.text_frame
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
            tf.word_wrap = False
            for i, line in enumerate(lines):
                p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                p.text = line
                p.font.name = "Segoe UI Semibold" if bold else FONT
                p.font.size, p.font.bold = Pt(size), False
                p.font.color.rgb = RGBColor.from_string(color)
                p.line_spacing = Pt(leading)
                p.space_after = Pt(0)
                p.space_before = Pt(0)
        return h

    def image(self, path, x, y, w, h):
        path = Path(path)
        iw, ih = Image.open(path).size
        factor = min(w/iw, h/ih)
        rw, rh = iw*factor, ih*factor
        xx, yy = x+(w-rw)/2, y+(h-rh)/2
        self.pdf.drawImage(ImageReader(str(path)), xx, self.h-yy-rh, rw, rh, mask="auto")
        if self.slide is not None:
            self.slide.shapes.add_picture(str(path), Pt(xx), Pt(yy), Pt(rw), Pt(rh))

    def footer(self, number, source="", dark=False):
        col = "ABC5B7" if dark else MUTED
        self.text("LLOYDS GREEN INSIGHTS  /  TEAM 218", 40, self.h-28, 310, 8, col, True)
        self.text(f"{number:02d}", self.w-57, self.h-28, 24, 9, col, True)
        if source:
            self.text(source, 40, self.h-47, self.w-90, 8, col)

    def finish(self):
        for x, y, w, h, text in self.bounds:
            if x < 0 or y < 0 or x+w > self.w+2 or y+h > self.h+2:
                raise ValueError(f"Text outside page: {text} ({x}, {y}, {w}, {h})")
        self.pdf.showPage()


def header(p, number, label, title, sub=""):
    p.text(f"{number:02d}  /  {label.upper()}", 40, 28, 870, 10, GREEN, True)
    p.text(title, 40, 59, 885, 32, INK, True, 38)
    if sub:
        p.text(sub, 40, 109, 865, 13, MUTED)


def card(p, x, y, w, h, number, title, body, dark=False):
    p.rect(x, y, w, h, FOREST if dark else WHITE, 12)
    p.text(number, x+22, y+19, w-44, 11, LIME if dark else GREEN, True)
    th = p.text(title, x+22, y+48, w-44, 21, WHITE if dark else INK, True)
    p.text(body, x+22, y+59+th, w-44, 13, "D6E5D9" if dark else MUTED)


def capture_data():
    path = ASSETS / "submission_data.json"
    if not path.exists():
        with urlopen("http://127.0.0.1:8000/business/summary", timeout=20) as r:
            summary = json.load(r)
        with urlopen("http://127.0.0.1:8000/business/optional", timeout=20) as r:
            optional = json.load(r)
        path.write_text(json.dumps({"snapshot_date": "2026-10-11", "summary": summary,
                                    "optional": optional}, indent=2), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def deck(data, metrics, llm):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Pt(960), Pt(540)
    prs.core_properties.title = "Lloyds Green Insights | Team 218"
    prs.core_properties.subject = "Problem, approach, solution and results"
    prs.core_properties.author = "Team 218"
    pdf = canvas.Canvas(str(OUT / "slides.pdf"), pagesize=(960, 540))
    pdf.setTitle("Lloyds Green Insights — Team 218")
    pdf.setAuthor("Team 218")
    def new(bg=CREAM):
        return Page(pdf, slide=prs.slides.add_slide(prs.slide_layouts[6]), bg=bg)

    p = new(FOREST)
    p.circle(575, 28, 360, "174C39")
    p.circle(635, 88, 240, "245D43")
    p.rect(40, 31, 67, 52, WHITE, 9)
    p.image(ROOT / "frontend/public/lloyds-horse.jpeg", 45, 35, 57, 43)
    p.text("LLOYDS\nGREEN INSIGHTS", 122, 39, 380, 15, WHITE, True, 19)
    p.text("Banking data.\nGreener decisions.", 40, 137, 493, 44, WHITE, True, 52)
    p.text("Relevant opportunities for every customer.\nAn explainable action plan for the bank.", 43, 267, 427, 17, "CEE0D1", leading=25)
    p.rect(527, 153, 394, 287, WHITE, 13)
    p.image(ASSETS / "customer-desktop.png", 535, 161, 378, 263)
    for x, value, label in [(43, "20,000", "synthetic customers"), (217, "6", "green schemes"), (358, "2", "dedicated portals")]:
        p.text(value, x, 377, 168, 29, LIME, True)
        p.text(label, x, 420, 167, 11, "CEE0D1")
    p.footer(1, "Lloyds PS1  •  Hackathon prototype  •  11 October 2026", True)
    p.finish()

    p = new()
    header(p, 2, "The problem", "Green intent needs a useful next step.", "A product catalogue becomes valuable when the right opportunity reaches the right person.")
    card(p, 40, 162, 280, 232, "01 / CUSTOMER", "Is this right for me?", "A generic green offer does not explain why it fits someone's home, travel or banking habits.")
    card(p, 340, 162, 280, 232, "02 / BANK", "Who should we help?", "Relationship teams need a practical shortlist, an estimate of interest and an environmental rationale.")
    card(p, 640, 162, 280, 232, "03 / TRUST", "Can we justify it?", "Eligibility, data quality and impact assumptions must stay visible when AI explains a recommendation.", True)
    p.text("OUR QUESTION", 42, 424, 150, 10, GREEN, True)
    p.text("How can everyday banking signals support credible green choices?", 42, 447, 864, 20, INK, True)
    p.footer(2)
    p.finish()

    p = new()
    header(p, 3, "The solution", "One decision engine. Two useful experiences.", "A shared recommendation contract keeps the customer explanation and bank evidence consistent.")
    card(p, 40, 155, 430, 137, "CUSTOMER PORTAL", "Understand the opportunity", "Personalised options, reasons, estimated impact and clear review states.")
    card(p, 490, 155, 430, 137, "BUSINESS PORTAL", "Turn insight into action", "Portfolio signals, opportunity landscape, six scheme filters and ranked contacts.", True)
    products = [("GP01", "EV Finance"), ("GP02", "Green Home Loan"), ("GP03", "Solar Finance"), ("GP04", "Paperless Banking"), ("GP05", "Green Investments"), ("GP06", "Green Loans")]
    for i, (code, name) in enumerate(products):
        x, y = 40+(i%3)*300, 315+(i//3)*75
        p.rect(x, y, 280, 61, WHITE, 9)
        p.text(code + (" / OPTIONAL" if i > 3 else " / CORE"), x+15, y+10, 250, 9, GREEN, True)
        p.text(name, x+15, y+29, 250, 15, INK, True)
    p.footer(3, "Customer: /customer   •   Bank: /business   •   Separate links; one underlying set of facts.")
    p.finish()

    p = new()
    header(p, 4, "Architecture & data", "From transactions to a traceable recommendation.")
    for x, value, label in [(40, "4.39M", "synthetic transactions"), (345, "12 months", "history before cutoff"), (650, "6 months", "future take-up labels")]:
        p.text(value, x, 127, 280, 29, GREEN, True)
        p.text(label, x, 168, 270, 12, MUTED)
    nodes = [("01", "Transactions", "Merchant text +\ncustomer attributes"), ("02", "Features", "Categorisation +\ncutoff-only signals"), ("03", "Propensity", "Calibrated probability\nfor each core product"), ("04", "Rules + impact", "Eligibility gates +\ntransparent estimates")]
    for i, (num, title, body) in enumerate(nodes):
        card(p, 40+i*223, 224, 209, 151, num, title, body, i == 3)
    p.rect(40, 397, 880, 67, PALE, 10)
    p.text("SHARED PYDANTIC CONTRACT", 58, 410, 305, 10, GREEN, True)
    p.text("Grounded explanation  →  FastAPI  →  React customer + business portals", 58, 432, 840, 17, INK, True)
    p.footer(4, "Fixed customer split: 14,000 train / 3,000 validation / 3,000 test. Train-only transforms; validation-only thresholds.")
    p.finish()

    p = new()
    header(p, 5, "Decision intelligence", "A score becomes an offer only after the checks.")
    steps = [("01", "Predict interest", "Per-product LightGBM with train-only cross-validation and sigmoid calibration."), ("02", "Check suitability", "Deterministic rules can rule out, request more data or flag human review."), ("03", "Estimate the difference", "Baseline-versus-project formulas expose inputs, factors and scenario assumptions."), ("04", "Explain the evidence", "Optional Gemini writes grounded JSON; validation and template fallback protect the facts.")]
    for i, (num, title, body) in enumerate(steps):
        y = 124+i*82
        p.circle(41, y+5, 36, GREEN if i<3 else FOREST)
        p.text(num, 49, y+13, 24, 12, WHITE, True)
        p.text(title, 97, y, 298, 19, INK, True)
        p.text(body, 401, y+1, 492, 13, MUTED)
    p.rect(40, 457, 880, 26, FOREST, 7)
    p.text("The language model explains decisions. Scores, eligibility and carbon estimates stay in code.", 54, 462, 846, 11, WHITE, True)
    p.footer(5)
    p.finish()

    p = new()
    header(p, 6, "Customer experience", "A greener choice, explained in everyday language.")
    p.rect(40, 124, 584, 354, WHITE, 12)
    p.image(ASSETS / "customer-desktop.png", 48, 132, 568, 338)
    for i, (title, body) in enumerate([( "Relevant to your life", "Reasons connect an option to the customer's observed habits."), ("See your potential impact", "Annual impact is presented with assumptions and clear units."), ("Six schemes, clear states", "Core and optional products share the same calm, accessible design.")]):
        y=139+i*105
        p.text(f"0{i+1}", 654, y, 233, 10, GREEN, True)
        title_height=p.text(title, 654, y+23, 242, 18, INK, True)
        p.text(body, 654, y+29+title_height, 242, 12, MUTED)
    p.footer(6, "Actual local frontend screenshot • Demo customer C23268 • Synthetic data; actions are previews.")
    p.finish()

    p = new()
    header(p, 7, "Business experience", "Find the opportunity. Prioritise the conversation.")
    p.rect(40, 123, 575, 352, WHITE, 12)
    p.image(ASSETS / "business-desktop.png", 48, 131, 559, 336)
    p.text("A portfolio you can act on", 643, 139, 269, 23, INK, True)
    for y, title, body in [(213, "See all six schemes", "GP05 and GP06 appear in the opportunity landscape and both scheme dropdowns."), (305, "Rank by interest or impact", "Expected CO₂e is visible alongside the contact shortlist."), (397, "Set realistic expectations", "Expected take-ups and validation hit rates accompany each core product.")]:
        p.text(title, 643, y, 269, 16, GREEN, True)
        p.text(body, 643, y+27, 269, 12, MUTED)
    p.footer(7, "Actual local frontend screenshot • Core totals remain separate from the optional extensions.")
    p.finish()

    p = new(FOREST)
    p.text("08  /  PORTFOLIO RESULTS", 40, 28, 880, 10, LIME, True)
    p.text("A quantified opportunity, with its assumptions.", 40, 60, 880, 31, WHITE, True)
    p.text("1,478", 40, 132, 412, 80, LIME, True, 88)
    p.text("tonnes CO₂e / year", 44, 231, 390, 23, WHITE, True)
    p.text("Modelled expected annual avoided emissions", 44, 272, 410, 13, "D0E1D5")
    p.rect(40, 312, 409, 59, "1B503B", 10)
    p.text("ASSUMPTION RANGE", 57, 322, 380, 9, LIME, True)
    p.text("1,072–1,884 tonnes CO₂e / year", 57, 340, 380, 19, WHITE, True)
    p.text("CORE PRODUCT CONTRIBUTIONS", 497, 141, 414, 10, LIME, True)
    bars=[("EV Finance", 1227.6283), ("Green Home Loan",128.6146), ("Solar Finance",121.4132), ("Paperless Banking",.334)]
    for i, (name, value) in enumerate(bars):
        y=177+i*48
        p.text(name, 497, y, 330, 12, WHITE)
        p.text(f"{value:,.1f} t", 833, y, 85, 12, LIME, True)
        p.rect(497, y+23, 418, 6, "285A45", 3)
        p.rect(497, y+23, max(2,418*value/1227.6283), 6, LIME, 2)
    for x, value, label in [(43,"5,632","core recommended opportunities"), (349,"181","review-flagged opportunities"), (651,"887","expected paperless accounts")]:
        p.text(value, x, 401, 281, 29, WHITE, True)
        p.text(label, x, 441, 281, 11, "D0E1D5")
    p.footer(8, "Local API snapshot • 11 Oct 2026 • Core products only. Potential impacts may overlap; range is not a confidence interval.", True)
    p.finish()

    p = new()
    header(p, 9, "Model evidence", "Useful ranking signals on a held-out validation split.", "Core LightGBM ROC-AUC, evaluated on applicable customers in the synthetic dataset.")
    names=["EV Finance", "Green Home Loan", "Solar Finance", "Paperless Banking"]
    for i, name in enumerate(names):
        key=f"GP0{i+1}"
        m=metrics[key]["val"]["lgbm"]
        y=159+i*66
        p.text(name, 42, y+3, 180, 14, INK, True)
        p.rect(233, y+5, 310, 21, PALE, 5)
        p.rect(233, y+5, 310*m["roc_auc"], 21, GREEN, 5)
        p.text(f'{m["roc_auc"]:.3f}', 561, y+2, 80, 17, GREEN, True)
        p.text(f'{m["lift_at_10pct"]:.1f}× lift @ top 10%', 655, y+4, 245, 13, MUTED)
    p.rect(40, 431, 880, 48, WHITE, 9)
    p.text("EVIDENCE, WITH LIMITS", 54, 439, 210, 9, GREEN, True)
    p.text("Synthetic validation is not a production outcome. Logistic regression scores slightly higher on GP01.", 54, 455, 845, 11, MUTED)
    p.footer(9, "Source: reports/ml/propensity_metrics.json • Stored evaluation; not newly retrained. No real-world take-up claim.")
    p.finish()

    p = new()
    header(p, 10, "Trust & validation", "The explanation is checked against the facts.")
    p.rect(40, 131, 358, 318, FOREST, 12)
    p.text(f'{llm["passed"]}/{llm["total_cases"]}', 65, 153, 307, 66, LIME, True)
    p.text("stored explanation cases passed", 66, 245, 299, 20, WHITE, True)
    p.text("16 AI-written explanations\n24 template fallbacks\n0 recorded grounding failures\n0 ruled-out offers", 66, 316, 300, 14, "D0E1D5", leading=25)
    for i, (title, body) in enumerate([( "Rules before persuasion", "Ruled-out and review-flagged products cannot become an actionable offer."), ("Unknown means unknown", "Unavailable impact appears as 'Not estimated', rather than a fabricated zero."), ("Fallback keeps the app useful", "The customer still receives a deterministic explanation when AI is unavailable.")]):
        y=142+i*104
        p.text(title, 436, y, 463, 20, INK, True)
        p.text(body, 436, y+34, 463, 14, MUTED)
    p.footer(10, "Source: reports/llm/eval_live.json • Saved 40-case evaluation. Confidence is a model heuristic, not a statistical guarantee.")
    p.finish()

    p = new()
    header(p, 11, "Optional extensions", "Two more schemes. The same evidence discipline.", "GP05 and GP06 are visible throughout the business and customer experiences.")
    p.rect(40, 154, 422, 311, WHITE, 12)
    p.image(ASSETS / "business-landscape.png", 52, 166, 398, 287)
    card(p, 490, 154, 430, 144, "GP05 / GREEN INVESTMENTS", "1,377 recommended", "Impact remains unestimated without the underlying fund holdings.", True)
    card(p, 490, 316, 430, 149, "GP06 / GREEN LOANS", "1,317 recommended", "Retrofit impact is estimated only where relevant inputs exist: 1,068 estimated; 249 unestimated.")
    p.footer(11, "Local optional API snapshot • Counts are opportunities, not unique customers. Optional impact is excluded from the core headline.")
    p.finish()

    p = new(FOREST)
    p.circle(650, 55, 243, "1A513C")
    p.circle(700, 105, 143, "2C6547")
    p.text("12  /  THE NEXT CHAPTER", 40, 28, 880, 10, LIME, True)
    p.text("Every recommendation.\nA reason.\nA measurable estimate.", 40, 97, 786, 43, WHITE, True, 54)
    p.text("Built today", 43, 302, 391, 15, LIME, True)
    p.text("A working React + FastAPI prototype, six schemes,\ntwo dedicated portals and reproducible evidence.", 43, 334, 408, 16, "D0E1D5", leading=24)
    p.text("Validate next", 501, 302, 395, 15, LIME, True)
    p.text("Real customer outcomes and unseen merchants.\nAuthentication, consent and fairness monitoring.\nAffordability review and deduplicated impact.", 501, 334, 395, 15, "D0E1D5", leading=25)
    p.rect(40, 434, 880, 43, "1B503B", 10)
    p.text("LOCAL DEMO", 56, 448, 118, 9, LIME, True)
    p.text("127.0.0.1:5173/customer     •     127.0.0.1:5173/business", 190, 444, 699, 15, WHITE, True)
    p.footer(12, "Team 218 • Lloyds PS1 • Prototype on synthetic data; not an official banking service.", True)
    p.finish()
    pdf.save()
    notes = [
        "Introduce Team 218 and Lloyds PS1. This is a working hackathon prototype on synthetic data. Start with the customer need: a relevant next step, then the bank need: a defensible contact strategy.",
        "The three audiences need relevance, prioritisation and trust. Frame these as the design problem rather than claiming measured market demand.",
        "There are four core products and two optional extensions. Both portals consume the same recommendation facts. The routes are separate links, not separate authentication boundaries.",
        "The 4.39 million transactions are generated locally with seed 42. The customer-level split is fixed. Features stop at 31 March 2026; future labels are separate. Sources: reports/ml/evaluation.md and contracts/schema.py.",
        "The model estimates interest, the deterministic gate handles rules and data quality, and the carbon engine computes an estimate. The optional language model only writes the explanation. It cannot override an earlier stage.",
        "Walk through the actual C23268 customer screenshot. Explain relevance and the annual impact estimate. Buttons are prototype previews, not real financial applications.",
        "Walk through the bank screenshot, then point out all six schemes, two filters and interest-versus-impact ranking. Expected take-ups are model expectations; validation hit rates describe historical synthetic validation performance.",
        "The headline is propensity-weighted annual avoided emissions for core RECOMMENDED opportunities. It is not measured savings. The range varies impact assumptions and is not a statistical confidence interval. The core total can overlap interventions. Optional products are excluded. Source: deliverables/assets/submission_data.json.",
        "ROC-AUC describes ranking on applicable validation customers, not adoption. Lift compares the top tenth with prevalence. The test split is separate. Do not claim that LightGBM is always the best model; logistic regression slightly exceeds it on GP01. Source: reports/ml/propensity_metrics.json.",
        "These are stored evaluation cases, not a fresh live benchmark. Of forty cases, sixteen used AI text and twenty-four used template fallback. Recorded grounding failures and ruled-out offers were zero. Source: reports/llm/eval_live.json.",
        "Optional schemes are restored in the landscape and filters. GP05 has no carbon estimate without fund holdings. GP06 only estimates relevant retrofit cases; 249 recommended cases are unestimated. Optional product totals are kept separate from core totals.",
        "Close with the working prototype and the next validation steps. Real-world outcomes, merchant generalisation, authentication, consent, fairness, affordability and deduplicated impact are still needed before deployment. Demo requires the local API and frontend to be running.",
    ]
    for slide, note in zip(prs.slides, notes):
        slide.notes_slide.notes_text_frame.text = note
    prs.save(OUT / "presentation.pptx")


def report(data, metrics, llm):
    pdf = canvas.Canvas(str(OUT / "final_report.pdf"), pagesize=(595.28, 841.89))
    pdf.setTitle("Lloyds Green Insights — Final Report")
    pdf.setAuthor("Team 218")
    def new(number, title, subtitle):
        p=Page(pdf, 595.28, 841.89)
        p.rect(0,0,595.28,9,FOREST)
        p.text("LLOYDS GREEN INSIGHTS  /  FINAL REPORT", 36, 27, 523, 9, GREEN, True)
        p.text(title, 36, 53, 523, 27, INK, True, 33)
        p.text(subtitle, 36, 96, 523, 10, MUTED)
        p.footer(number)
        return p
    def section(p, title, body, y, w=523, x=36):
        p.text(title, x, y, w, 14, INK, True)
        h=p.text(body, x, y+25, w, 10.3, MUTED, leading=15)
        return y+25+h+20

    p=new(1, "Banking signals. Greener choices.", "Team 218 • Lloyds PS1 • Current implementation • 11 October 2026")
    y=section(p,"Problem & solution", "Customers need green options that fit their lives; banks need evidence for whom to contact and why. Lloyds Green Insights turns synthetic customer and transaction data into product-level interest scores, eligibility decisions, environmental estimates and grounded explanations. A dedicated customer portal and a separate business portal display the same underlying recommendation facts.", 137)
    p.text("Six schemes, one coherent experience",36,y,523,14,INK,True)
    products=[("GP01", "EV Finance", "Core"), ("GP02", "Green Home Loan", "Core"), ("GP03", "Solar Finance", "Core"), ("GP04", "Paperless Banking", "Core"), ("GP05", "Green Investments", "Optional"), ("GP06", "Green Loans", "Optional")]
    ty=y+27
    for i,(code,name,kind) in enumerate(products):
        yy=ty+i*26
        p.rect(36, yy, 523, 25, WHITE if i%2==0 else PALE, 3)
        p.text(code,48,yy+6,65,9.5,GREEN,True)
        p.text(name,122,yy+6,330,9.5,INK)
        p.text(kind,481,yy+6,69,9,MUTED)
    y=ty+173
    y=section(p,"End-to-end architecture", "Transactions and attributes → categorisation and cutoff-only features → calibrated propensity models → deterministic eligibility and quality rules → impact engine → shared Pydantic recommendation contract → optional grounded explanation → FastAPI → React 19 / TypeScript portals. The language model cannot change scores, rules or environmental calculations.",y)
    y=section(p,"Implemented features", "Customer: personalised recommendations, plain-language reasons, potential impact, six product cards, visible review states and preview actions. Business: portfolio metrics with an emissions range, six-row opportunity landscape, expected take-ups, validation hit rates, segment and contact filters for all six schemes, and interest/impact contact ranking with expected CO₂e. GP05 impact ranking is unavailable where the estimate is missing.",y)
    section(p,"Reproducibility & scope", "The seeded local pipeline generates the dataset and model artifacts; no externally hosted dataset or weights are required. The repository includes source, contracts, evaluation reports and automated checks. This is a synthetic-data hackathon prototype: separate routes are not authentication, and customer actions do not submit a real bank application. Bank review and affordability assessment remain necessary.",y)
    p.finish()

    p=new(2,"Approach & evaluation", "Train on the past. Preserve eligibility. Explain only what the evidence supports.")
    y=section(p,"Data & leakage control", "The full build contains 20,000 synthetic UK customers and 4,390,488 transactions, generated with seed 42. History runs from 1 April 2025 to the 31 March 2026 cutoff; six-month take-up labels cover April–September 2026. A fixed customer split assigns 14,000 train, 3,000 validation and 3,000 test customers. Features use pre-cutoff information only. Preprocessing and calibration are fitted on training data; recommendation thresholds are selected on validation.",137)
    y=section(p,"Interest models & category signals", "Merchant strings are categorised using character TF-IDF and logistic regression. Core per-product LightGBM models use training cross-validation for early stopping and out-of-fold calibration selection; sigmoid calibration was selected for all four. Confidence combines bootstrap agreement and data completeness and is a heuristic. The validation metrics below are stored results on applicable synthetic customers, not a measured deployment outcome.",y)
    ty=y
    p.rect(36,ty,523,27,FOREST,4)
    for xx,label,ww in [(47,"Core product",203),(260,"ROC-AUC",85),(354,"PR-AUC",78),(444,"Top-10% lift",107)]:
        p.text(label,xx,ty+7,ww,9,WHITE,True)
    for i,name in enumerate(["EV Finance","Green Home Loan","Solar Finance","Paperless Banking"]):
        yy=ty+28+i*29
        m=metrics[f"GP0{i+1}"]["val"]["lgbm"]
        p.rect(36,yy,523,28,WHITE if i%2==0 else PALE,3)
        for xx,value,ww in [(47,name,203),(260,f'{m["roc_auc"]:.3f}',85),(354,f'{m["pr_auc"]:.3f}',78),(444,f'{m["lift_at_10pct"]:.2f}×',107)]:
            p.text(value,xx,yy+7,ww,9.4,INK)
    y=ty+156
    y=section(p,"Rules, impact & explanations", "Deterministic rules assign RECOMMENDED, NOT_RECOMMENDED, RULED_OUT or INSUFFICIENT_DATA. Conflicts can require human review; ruled-out or review-flagged products cannot be offered through an actionable control. The carbon engine compares baseline and project scenarios using documented factors and assumptions, returning formulas, inputs and provenance. Emissions, electricity, paper and adoption use distinct units. Gemini optionally produces JSON explanations with grounding checks, one retry and deterministic fallback.",y)
    section(p,"Limits revealed by evaluation", "Merchant classification scores perfectly on the generator's closed merchant list, but only 0.53 accuracy on 32 handwritten unseen merchants and 0.50 on a held-out-brand test. Logistic regression slightly exceeds LightGBM on GP01 ROC-AUC. Confidence separation does not consistently improve outcomes for GP04. Real-world data, calibration drift, fairness and financial suitability need further validation before deployment.",y)
    p.text("Evidence: reports/ml/propensity_metrics.json; reports/ml/evaluation.md; reports/carbon/methodology.md; contracts/schema.py",36,774,523,8,MUTED)
    p.finish()

    p=new(3,"Results & working product", "Current local API snapshot + stored model and explanation evaluations")
    for x,value,label in [(36,"5,632","core recommendations"),(214,"1,478 t","expected CO₂e / year"),(392,"181","review-flagged opportunities")]:
        p.rect(x,132,167,78,FOREST,9)
        p.text(value,x+12,145,143,25,LIME,True)
        p.text(label,x+12,181,145,8.5,WHITE)
    p.text("Modelled core emissions range: 1,072–1,884 tonnes CO₂e/year. This is an assumption range, not a confidence interval; product impacts may overlap and are not deduplicated.",36,226,523,10,MUTED,leading=14)
    p.image(ASSETS / "customer-desktop.png",36,281,252,175)
    p.image(ASSETS / "business-desktop.png",307,281,252,175)
    p.text("Customer portal • personalised options",36,462,252,8.5,GREEN,True)
    p.text("Business portal • portfolio and prioritisation",307,462,252,8.5,GREEN,True)
    y=section(p,"Portfolio & optional schemes", "Core recommendations total 5,632: GP01 2,580; GP02 1,016; GP03 550; GP04 1,486. Expected annual avoided CO₂e is approximately 1,228 t from EV finance, 129 t from home retrofit, 121 t from solar and 0.334 t from paperless. Paperless also has 49,824 expected sheets avoided and 887 expected digital adoptions. Optional counts are GP05 1,377 and GP06 1,317. GP05 carbon is unestimated; GP06 has 1,068 estimates and 249 missing estimates. Optional impacts are excluded from the core totals.",490)
    y=section(p,"Validation & practical next steps", "The saved live-explanation evaluation passed 40/40 cases: 16 AI explanations and 24 template fallbacks, with no recorded grounding failures or ruled-out offers. The updated frontend production build and 11 targeted backend/frontend unit tests pass. Extend evaluation with real outcomes and unseen merchants; add authentication, consent controls and fairness monitoring; deduplicate intervention impacts. These results demonstrate a working prototype, not real-world environmental savings.",y)
    p.text("Sources: deliverables/assets/submission_data.json; reports/ml/propensity_metrics.json; reports/llm/eval_live.json. Frontend images captured locally on 11 October 2026. Prototype branding does not imply an official bank service.",36,760,523,8,MUTED,leading=11)
    p.finish()
    pdf.save()


def previews():
    for filename, cols, scale in [("slides.pdf",3,.48),("final_report.pdf",3,.6)]:
        doc=fitz.open(OUT/filename)
        thumbs=[]
        for page in doc:
            pix=page.get_pixmap(matrix=fitz.Matrix(scale,scale),alpha=False)
            im=Image.frombytes("RGB",(pix.width,pix.height),pix.samples)
            thumbs.append(im)
        tw=max(im.width for im in thumbs)+18
        th=max(im.height for im in thumbs)+26
        sheet=Image.new("RGB",(cols*tw,((len(thumbs)+cols-1)//cols)*th),"#d9dfd6")
        draw=ImageDraw.Draw(sheet)
        for i,im in enumerate(thumbs):
            x,y=(i%cols)*tw+9,(i//cols)*th+7
            sheet.paste(im,(x,y))
            draw.text((x,y+im.height+3),f"{i+1:02d}",fill="#153d31")
        sheet.save(ASSETS/(filename.replace(".pdf","-overview.png")))
        print(f"{filename}: {len(doc)} pages")
        doc.close()


if __name__=="__main__":
    ASSETS.mkdir(parents=True,exist_ok=True)
    snapshot=capture_data()
    metrics=json.loads((ROOT/"reports/ml/propensity_metrics.json").read_text())
    llm=json.loads((ROOT/"reports/llm/eval_live.json").read_text())
    deck(snapshot,metrics,llm)
    report(snapshot,metrics,llm)
    previews()
    print("Created editable presentation.pptx, matching slides.pdf and final_report.pdf")
