"""Builds the two submission decks with python-pptx.

    .venv/bin/python docs/build_decks.py [repo_url]

Writes docs/Solution_Presentation.pptx (5 slides) and docs/Scalability_Approach.pptx (3 slides).
"""
from __future__ import annotations

import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

OUT = Path(__file__).parent
REPO = sys.argv[1] if len(sys.argv) > 1 else "github.com/<you>/marico-ai-telecaller"

# Palette: deep coconut-husk green, saffron accent, mint support.
DARK = RGBColor(0x10, 0x30, 0x2E)
DARK2 = RGBColor(0x1B, 0x47, 0x43)
SAFFRON = RGBColor(0xF2, 0xA5, 0x41)
MINT = RGBColor(0x7F, 0xC8, 0xA9)
TINT = RGBColor(0xEE, 0xF5, 0xF2)
INK = RGBColor(0x1E, 0x29, 0x28)
MUTED = RGBColor(0x5B, 0x6B, 0x69)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LINE = RGBColor(0xC9, 0xD9, 0xD4)
HEAD, BODY = "Cambria", "Calibri"
W, H = 13.333, 7.5


def deck():
    p = Presentation()
    p.slide_width, p.slide_height = Inches(W), Inches(H)
    return p


def slide(p, dark=False):
    s = p.slides.add_slide(p.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = DARK if dark else WHITE
    return s


def text(s, x, y, w, h, content, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False, space=4):
    """content: str, or list of paragraphs; a paragraph is str or list of (text, {opts}) runs."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = content if isinstance(content, list) else [content]
    for i, para in enumerate(paras):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.alignment = align
        par.space_after = Pt(space)
        runs = para if isinstance(para, list) else [(para, {})]
        for t, o in runs:
            r = par.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic)
            f.color.rgb = o.get("color", color)
    return tb


def bullets(s, x, y, w, h, items, size=14, color=INK, space=8, mark=None):
    """Bulleted list with a proper hanging indent (wrapped lines align with the text)."""
    from pptx.oxml.ns import qn
    tb = text(s, x, y, w, h, list(items), size=size, color=color, space=space)
    for par in tb.text_frame.paragraphs:
        pPr = par._p.get_or_add_pPr()
        pPr.set("marL", str(int(Inches(0.24))))
        pPr.set("indent", str(-int(Inches(0.24))))
        clr = pPr.makeelement(qn("a:buClr"), {})
        srgb = clr.makeelement(qn("a:srgbClr"), {"val": str(mark or SAFFRON)})
        clr.append(srgb)
        pPr.append(clr)
        pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"}))
        pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
    return tb


def box(s, x, y, w, h, fill=TINT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if line:
        sh.line.color.rgb = line
        sh.line.width = Pt(1)
    else:
        sh.line.fill.background()
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = radius
    sh.shadow.inherit = False
    return sh


def dot(s, x, y, d, label, fill=SAFFRON, color=DARK, size=14):
    c = box(s, x, y, d, d, fill=fill, shape=MSO_SHAPE.OVAL)
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    par = tf.paragraphs[0]
    par.alignment = PP_ALIGN.CENTER
    r = par.add_run()
    r.text = label
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), True, color, BODY
    return c


def arrow(s, x, y, w, h=0.32, fill=SAFFRON, shape=MSO_SHAPE.RIGHT_ARROW):
    return box(s, x, y, w, h, fill=fill, shape=shape)


def title(s, t, sub=None, dark=False):
    text(s, 0.6, 0.45, W - 1.2, 0.8, t, size=34, bold=True, font=HEAD, color=WHITE if dark else DARK)
    if sub:
        text(s, 0.6, 1.2, W - 1.2, 0.5, sub, size=16, color=MINT if dark else MUTED)


def footer(s, label, n, dark=False):
    text(s, 0.6, H - 0.45, 8, 0.3, label, size=10, color=MINT if dark else MUTED)
    text(s, W - 1.6, H - 0.45, 1.0, 0.3, str(n), size=10, color=MINT if dark else MUTED, align=PP_ALIGN.RIGHT)


def chip(s, x, y, label, fill, color=DARK, w=1.05):
    c = box(s, x, y, w, 0.3, fill=fill, radius=0.5)
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    par = tf.paragraphs[0]
    par.alignment = PP_ALIGN.CENTER
    r = par.add_run()
    r.text = label
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(10), True, color, BODY


# ---------------------------------------------------------------- Solution presentation (5)
def solution():
    p = deck()
    F = "AI Telecaller for General Trade · Solution"

    # 1. Title + what it does
    s = slide(p, dark=True)
    text(s, 0.7, 0.9, 7.4, 2.2, "An AI telecaller that takes kirana reorders in the retailer's own language",
         size=38, bold=True, font=HEAD, color=WHITE)
    text(s, 0.7, 3.3, 7.0, 1.6, [
        "It calls the retailer in their calling window, checks it is the owner, suggests what is due from "
        "their purchase history, takes the order against live distributor stock, reads it back and writes "
        "a clean order record for the distributor.",
    ], size=16, color=TINT)
    text(s, 0.7, 5.35, 7.0, 0.9, [[("Working prototype: ", {"bold": True, "color": SAFFRON}),
                                   (REPO, {"color": WHITE})]], size=14)
    stats = [("10", "Indian languages in the pilot data, each spoken in its own script"),
             ("15", "agent tools; order rules enforced in code, not in the prompt"),
             ("19", "workbook call scenarios run as automated tests"),
             ("~1 s", "speech recognition per turn (Gemini); local fallback")]
    for i, (big, small) in enumerate(stats):
        y = 0.9 + i * 1.42
        box(s, 8.6, y, 4.1, 1.22, fill=DARK2, radius=0.12)
        text(s, 8.85, y + 0.12, 1.4, 1.0, big, size=32, bold=True, font=HEAD, color=SAFFRON,
             anchor=MSO_ANCHOR.MIDDLE)
        text(s, 10.25, y + 0.12, 2.3, 1.0, small, size=12, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    footer(s, F, 1, dark=True)

    # 2. Architecture
    s = slide(p)
    title(s, "Solution architecture", "Five swappable modules; the language model plans the call, code owns the data")
    stages = [("Retailer", "Phone call\n(prototype: browser mic\nor typed lines)"),
              ("Speech in / out", "Speech-to-text and\ntext-to-speech, chosen\nper language"),
              ("Agent brain", "LLM with tool use:\ngreets, recommends,\nnegotiates, confirms"),
              ("Call session", "Business rules:\nidentity, stock, units,\nread-back, outcomes"),
              ("Data layer", "Retailer master, purchase\nhistory, distributor stock,\npreferences")]
    bw, gap, x0, y0 = 2.05, 0.45, 0.6, 2.0
    for i, (h, d) in enumerate(stages):
        x = x0 + i * (bw + gap)
        core = i in (2, 3)
        box(s, x, y0, bw, 1.85, fill=DARK if core else TINT, radius=0.1)
        text(s, x + 0.15, y0 + 0.18, bw - 0.3, 0.45, h, size=17, bold=True, font=HEAD,
             color=SAFFRON if core else DARK)
        text(s, x + 0.15, y0 + 0.75, bw - 0.3, 1.3, d.split("\n"), size=12,
             color=WHITE if core else INK, space=0)
        if i < len(stages) - 1:
            arrow(s, x + bw + 0.06, y0 + 0.77, gap - 0.12, fill=SAFFRON)
    text(s, 0.6, 4.4, 12, 0.4, "Every call produces structured outputs", size=16, bold=True, color=DARK)
    outs = [("Order record (JSON)", "lines, units, prices, total, call ID; ready for the distributor's order system"),
            ("Call log and events", "identity check, language, objections, outcome, full tool trail"),
            ("Follow-ups", "callback time, complaint ticket, hand-off to a human salesperson"),
            ("Market signals", "competitor mentions, price feedback, do-not-call requests")]
    for i, (h, d) in enumerate(outs):
        x = 0.6 + i * 3.08
        box(s, x, 4.9, 2.9, 1.55, fill=WHITE, line=LINE, radius=0.08)
        dot(s, x + 0.18, 5.05, 0.42, str(i + 1), size=13)
        text(s, x + 0.72, 5.08, 2.05, 0.4, h, size=14, bold=True, color=DARK)
        text(s, x + 0.18, 5.6, 2.6, 0.85, d, size=12, color=MUTED)
    footer(s, F, 2)

    # 3. Call flow + guardrails
    s = slide(p)
    title(s, "How a call runs, and what the code will not allow",
          "The model chooses words; every fact and every order change goes through a tool that checks it")
    steps = [("Greet and verify", "Confirms it is the owner before sharing any history"),
             ("Recommend", "Items due for reorder, quoted with last order quantity"),
             ("Capture the order", "Product, pack size and pieces; corrections replace, not add"),
             ("Check stock", "Caps at available units; offers one alternative and one cross-sell"),
             ("Read back and confirm", "Speaks every line and the total; needs a fresh yes"),
             ("Record and close", "Writes the order JSON and the call outcome")]
    for i, (h, d) in enumerate(steps):
        y = 1.95 + i * 0.8
        dot(s, 0.6, y, 0.5, str(i + 1), size=15)
        if i < len(steps) - 1:
            box(s, 0.83, y + 0.5, 0.04, 0.3, fill=LINE, shape=MSO_SHAPE.RECTANGLE)
        text(s, 1.3, y - 0.02, 5.4, 0.35, h, size=15, bold=True, color=DARK)
        text(s, 1.3, y + 0.3, 5.4, 0.4, d, size=12, color=MUTED)
    box(s, 7.2, 1.85, 5.55, 4.95, fill=DARK, radius=0.06)
    text(s, 7.5, 2.05, 5.0, 0.4, "Enforced in code", size=18, bold=True, font=HEAD, color=SAFFRON)
    rules = ["No purchase history or prices before identity is confirmed",
             "Never sells more than the distributor's available stock",
             "Out-of-stock items refused, alternative offered once",
             "Pieces only: no guessing box or case conversions",
             "Confirm only after the latest order was read back",
             "Outcome \"order placed\" only if an order was confirmed",
             "Do-not-call retailers are never dialled"]
    text(s, 7.5, 2.65, 5.0, 3.0, [[("✓  ", {"color": MINT, "bold": True}), (r, {})] for r in rules],
         size=14, color=WHITE, space=9)
    text(s, 7.5, 5.65, 5.0, 1.0, [[("Also handled: ", {"bold": True, "color": SAFFRON}),
                                   ("wrong person, call me later, complaints, language switch mid-call, "
                                    "angry retailer, hand-off to a human.", {})]], size=12, color=TINT)
    footer(s, F, 3)

    # 4. Technology stack
    s = slide(p)
    title(s, "Technology stack", "Each layer sits behind one interface and is chosen in .env, so any part can be swapped")
    rows = [("Layer", "Prototype (running today)", "Production choice", "Swap point"),
            ("Speech-to-text", "Gemini 3.5 Transcribe; local fallback Whisper large-v3-turbo (Apple GPU)",
             "Sarvam Saaras v4 or Gemini, local model as fallback", "voice/registry.py"),
            ("Conversation", "Qwen3 8B via Ollama (fully local) or Claude Opus 5.5",
             "Claude Opus 5.5 with tool use", "agent/llm.py"),
            ("Text-to-speech", "Gemini 3.8 Flash-Lite TTS; local fallback Meta MMS-TTS",
             "Sarvam Bulbul v3 or Gemini TTS", "voice/registry.py"),
            ("Business logic", "Python call session with 15 tools", "Same code as a stateless service",
             "agent/session.py"),
            ("API and console", "FastAPI, web console: mic, live order, tool trail, JSON",
             "FastAPI behind a telephony gateway", "server.py"),
            ("Data", "Synthetic workbook (100 retailers, 20 SKUs, 10 distributors)",
             "Distributor DMS / ERP feeds into Postgres", "agent/data.py"),
            ("Testing", "19 scenarios: simulated retailer + judge model, plus code checks",
             "Same suite per language as a release gate", "tests/scenarios.py")]
    cw = [1.95, 4.45, 3.65, 2.1]
    tbl = s.shapes.add_table(len(rows), 4, Inches(0.6), Inches(1.85), Inches(sum(cw)), Inches(4.9)).table
    for j, wdt in enumerate(cw):
        tbl.columns[j].width = Inches(wdt)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(0.52 if i == 0 else 0.6)
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = DARK if i == 0 else (TINT if i % 2 else WHITE)
            c.margin_left = c.margin_right = Inches(0.1)
            c.margin_top = c.margin_bottom = Inches(0.04)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.word_wrap = True
            par = tf.paragraphs[0]
            r = par.add_run()
            r.text = val
            r.font.name = "Courier New" if (j == 3 and i) else BODY
            r.font.size = Pt(13 if i == 0 else (11 if j == 3 else 12))
            r.font.bold = i == 0 or j == 0
            r.font.color.rgb = SAFFRON if i == 0 else (DARK if j == 0 else INK)
    footer(s, F, 4)

    # 5. Integrations
    s = slide(p)
    title(s, "Key integrations", "What the telecaller plugs into, and how far each is built in the prototype")
    hub = box(s, 5.17, 3.35, 3.0, 1.3, fill=DARK, radius=0.2)
    text(s, 5.17, 3.35, 3.0, 1.3, ["AI telecaller", [("agent + call session", {"size": 12, "color": MINT, "bold": False})]],
         size=18, bold=True, font=HEAD, color=SAFFRON, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space=0)
    cards = [("Distributor DMS / OMS", "Pushes the order JSON; pulls live stock and prices", "Simulated", MINT),
             ("Telephony and dialer", "Exotel, Twilio or SIP; call windows, retries, recording", "Simulated", MINT),
             ("Sales data", "Purchase history, schemes, SKU master from Marico systems", "Built", SAFFRON),
             ("WhatsApp / SMS", "Order summary and invoice link after the call", "Planned", LINE),
             ("Sales team / CRM", "Escalations, complaints, callbacks land as tasks", "Simulated", MINT),
             ("Analytics and QA", "Outcomes, judge scores, market insights to a dashboard", "Built", SAFFRON)]
    pos = [(0.6, 1.85), (0.6, 3.55), (0.6, 5.25), (8.73, 1.85), (8.73, 3.55), (8.73, 5.25)]
    for (h, d, st, col), (x, y) in zip(cards, pos):
        box(s, x, y, 4.0, 1.45, fill=TINT, radius=0.1)
        text(s, x + 0.2, y + 0.15, 2.55, 0.4, h, size=15, bold=True, color=DARK)
        chip(s, x + 2.8, y + 0.17, st, col)
        text(s, x + 0.2, y + 0.62, 3.6, 0.8, d, size=12, color=MUTED)
        left = x < 5
        ax = x + 4.0 + 0.05 if left else 8.17 + 0.05
        arrow(s, ax, y + 0.58, 0.46, h=0.26, fill=LINE, shape=MSO_SHAPE.LEFT_RIGHT_ARROW)
    text(s, 4.95, 5.0, 3.45, 1.4, [[("Built", {"bold": True, "color": DARK}), (" runs in the prototype. ", {}),
                                    ("Simulated", {"bold": True, "color": DARK}),
                                    (" has the same data contract, written to local files. ", {}),
                                    ("Planned", {"bold": True, "color": DARK}), (" is next.", {})]],
         size=11, color=MUTED, align=PP_ALIGN.CENTER)
    footer(s, F, 5)
    p.save(OUT / "Solution_Presentation.pptx")


# ---------------------------------------------------------------- Scalability approach (3)
def scalability():
    p = deck()
    F = "AI Telecaller for General Trade · Scalability approach"

    # 1. Phases
    s = slide(p)
    title(s, "From pilot to 5 lakh retailers in three gated phases",
          "Each phase widens reach only after the previous one meets its quality gate")
    phases = [("Pilot", "8 weeks", "1–2 distributors · ~1,000 retailers · Hindi + 1 regional language",
               ["Humans listen to 1 in 5 calls", "Orders reach the DMS as a hand-off file", "Tune prompts and voice per language", "Compare against field-sales reorders"],
               "Gate: order accuracy ≥ 98%, opt-out < 2%"),
              ("Regional", "3–4 months", "1 region · 25–50k retailers · 5 languages",
               ["Live DMS / OMS integration", "Dialer with call windows and retries", "Automatic QA scoring on every call", "WhatsApp order summary after each call"],
               "Gate: cost per order below field-call cost"),
              ("National", "6–9 months", "5 lakh retailers · 11+ languages · all regions",
               ["Autoscaled call workers per region", "New language = config + test set", "Regional escalation desks", "Field sales freed for new outlets"],
               "Gate: steady weekly reorder coverage")]
    for i, (h, t, scope, items, gate) in enumerate(phases):
        x = 0.6 + i * 4.13
        dark = i == 2
        box(s, x, 1.95, 3.9, 4.85, fill=DARK if dark else TINT, radius=0.06)
        dot(s, x + 0.25, 2.15, 0.55, str(i + 1), fill=SAFFRON, size=16)
        text(s, x + 0.95, 2.13, 2.8, 0.4, h, size=22, bold=True, font=HEAD, color=WHITE if dark else DARK)
        text(s, x + 0.95, 2.55, 2.8, 0.3, t, size=12, color=MINT if dark else MUTED)
        text(s, x + 0.25, 3.0, 3.45, 0.8, scope, size=14, bold=True, color=SAFFRON if dark else DARK)
        bullets(s, x + 0.25, 3.85, 3.45, 1.9, items, size=14, color=WHITE if dark else INK, space=7)
        box(s, x + 0.25, 5.85, 3.4, 0.7, fill=DARK2 if dark else WHITE, radius=0.15)
        text(s, x + 0.4, 5.85, 3.1, 0.7, gate, size=12, bold=True, color=WHITE if dark else DARK,
             anchor=MSO_ANCHOR.MIDDLE)
        if i < 2:
            arrow(s, x + 3.92, 4.1, 0.2, h=0.4, fill=SAFFRON)
    footer(s, F, 1)

    # 2. Capacity + architecture
    s = slide(p)
    title(s, "What 5 lakh retailers means for capacity",
          "Sized from the pilot data: retailers reorder every 18 days on average (4 to 33)")
    nums = [("5,00,000", "retailers"), ("~33,000", "calls a day, 6-day week"),
            ("~1 lakh", "call minutes a day at ~3 min"), ("~600", "concurrent calls at peak (~200 average)")]
    for i, (big, small) in enumerate(nums):
        y = 1.95 + i * 1.2
        text(s, 0.6, y, 2.9, 0.6, big, size=30, bold=True, font=HEAD, color=DARK)
        text(s, 0.6, y + 0.6, 3.6, 0.4, small, size=13, color=MUTED)
    text(s, 0.6, 6.7, 4.0, 0.4, "Peak assumes calls bunch into 2-hour calling windows.", size=10, color=MUTED, italic=True)
    flow = [("Scheduler", "Due date, order value, calling window, DNC, retries"),
            ("Call workers", "Stateless; autoscale per region; one call each"),
            ("Speech pools", "Per language; cloud first, local model failover"),
            ("LLM gateway", "Rate limits, provider fallback, cached retailer context"),
            ("Event bus", "Orders, outcomes, insights to DMS, CRM, warehouse")]
    box(s, 4.75, 1.85, 8.0, 4.95, fill=TINT, radius=0.05)
    text(s, 5.05, 2.0, 7.5, 0.4, "Architecture at scale", size=17, bold=True, font=HEAD, color=DARK)
    for i, (h, d) in enumerate(flow):
        y = 2.55 + i * 0.83
        box(s, 5.05, y, 2.3, 0.62, fill=DARK, radius=0.15)
        text(s, 5.05, y, 2.3, 0.62, h, size=14, bold=True, color=SAFFRON, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
        text(s, 7.6, y, 4.95, 0.62, d, size=13, color=INK, anchor=MSO_ANCHOR.MIDDLE)
        if i < len(flow) - 1:
            arrow(s, 6.08, y + 0.63, 0.24, h=0.2, fill=SAFFRON, shape=MSO_SHAPE.DOWN_ARROW)
    footer(s, F, 2)

    # 3. Languages, geographies, operations
    s = slide(p)
    title(s, "Across languages and geographies without a rewrite",
          "What changes per language or region is configuration, data and tests; the agent stays the same")
    cols = [("Languages", ["Agent already speaks each language in its own script and follows a mid-call switch",
                           "Speech providers cover 11 Indian languages (Sarvam) and 100+ (Gemini)",
                           "Go-live per language: the 19 scenarios translated and checked by native speakers",
                           "Brand and product names fed to speech-to-text as key terms"]),
            ("Geographies", ["One data connector per distributor system; same order contract everywhere",
                             "Regional catalogue, prices and schemes loaded per distributor",
                             "Calling windows follow local shop hours, holidays and festivals",
                             "Data stored in Indian cloud regions"]),
            ("Operations and trust", ["Consent, DND and call-recording notice built into the opening",
                                      "Personal data kept to what the order needs (DPDP Act)",
                                      "Every call scored automatically; people review a daily sample",
                                      "Cost per order tracked; simple turns can go to smaller models"])]
    notes = ["Today: 10 languages in the pilot data, all tested by script",
             "Today: 10 distributors, one shared order format",
             "Today: 19-scenario judge harness already runs"]
    for i, (h, items) in enumerate(cols):
        x = 0.6 + i * 4.13
        box(s, x, 1.95, 3.9, 4.85, fill=DARK if i == 1 else TINT, radius=0.06)
        text(s, x + 0.3, 2.15, 3.3, 0.5, h, size=20, bold=True, font=HEAD, color=SAFFRON if i == 1 else DARK)
        bullets(s, x + 0.3, 2.85, 3.35, 2.9, items, size=14, color=WHITE if i == 1 else INK, space=9)
        box(s, x + 0.25, 5.85, 3.4, 0.7, fill=DARK2 if i == 1 else WHITE, radius=0.15)
        text(s, x + 0.4, 5.85, 3.1, 0.7, notes[i], size=12, bold=True, color=WHITE if i == 1 else DARK,
             anchor=MSO_ANCHOR.MIDDLE)
    footer(s, F, 3)
    p.save(OUT / "Scalability_Approach.pptx")


if __name__ == "__main__":
    solution()
    scalability()
    print("wrote", OUT / "Solution_Presentation.pptx", OUT / "Scalability_Approach.pptx")
