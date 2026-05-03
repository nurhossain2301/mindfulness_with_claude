from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER

OUTPUT = "/home/bashlab/nur/claud_mindfulness/artifacts/icassp_novelty_suggestions.pdf"

doc = SimpleDocTemplate(
    OUTPUT,
    pagesize=letter,
    leftMargin=1*inch, rightMargin=1*inch,
    topMargin=1*inch, bottomMargin=1*inch
)

styles = getSampleStyleSheet()

# Custom styles
title_style = ParagraphStyle(
    "Title", parent=styles["Title"],
    fontSize=18, spaceAfter=6, textColor=colors.HexColor("#1a1a2e")
)
subtitle_style = ParagraphStyle(
    "Subtitle", parent=styles["Normal"],
    fontSize=11, spaceAfter=16, textColor=colors.HexColor("#4a4a6a"),
    alignment=TA_CENTER
)
h1_style = ParagraphStyle(
    "H1", parent=styles["Heading1"],
    fontSize=14, spaceBefore=18, spaceAfter=6,
    textColor=colors.HexColor("#1a3a5c"), borderPad=4
)
h2_style = ParagraphStyle(
    "H2", parent=styles["Heading2"],
    fontSize=12, spaceBefore=12, spaceAfter=4,
    textColor=colors.HexColor("#1a5276")
)
body_style = ParagraphStyle(
    "Body", parent=styles["Normal"],
    fontSize=10, spaceAfter=6, leading=15
)
bullet_style = ParagraphStyle(
    "Bullet", parent=styles["Normal"],
    fontSize=10, spaceAfter=4, leading=14,
    leftIndent=16, bulletIndent=4
)
code_style = ParagraphStyle(
    "Code", parent=styles["Normal"],
    fontSize=8.5, spaceAfter=6, leading=13,
    fontName="Courier", backColor=colors.HexColor("#f4f4f4"),
    leftIndent=20, rightIndent=10, borderPad=6,
    textColor=colors.HexColor("#2c3e50")
)
label_style = ParagraphStyle(
    "Label", parent=styles["Normal"],
    fontSize=9, textColor=colors.HexColor("#7f8c8d"), spaceAfter=2
)

def section_rule():
    return HRFlowable(width="100%", thickness=1, color=colors.HexColor("#bdc3c7"), spaceAfter=4)

def tier_badge(text, color_hex):
    return Paragraph(
        f'<font color="{color_hex}"><b>{text}</b></font>',
        ParagraphStyle("Badge", parent=styles["Normal"], fontSize=11,
                       spaceBefore=14, spaceAfter=2, textColor=colors.HexColor(color_hex))
    )

story = []

# ── Title ──────────────────────────────────────────────────────────────────
story.append(Paragraph("ICASSP Novelty Suggestions", title_style))
story.append(Paragraph(
    "Enhancing LLM-Based Mindfulness Prediction from IMU Data<br/>"
    "WPI BashLab · May 2026",
    subtitle_style
))
story.append(section_rule())
story.append(Spacer(1, 8))

# ── Current Status ─────────────────────────────────────────────────────────
story.append(Paragraph("Current System Summary", h1_style))
story.append(Paragraph(
    "The existing pipeline converts 74 statistical IMU features into structured natural language "
    "and fine-tunes Llama 3.1 8B with LoRA (rank=16) to predict three post-session mindfulness "
    "skills — concentration, clarity, and equanimity — each bucketed into low / medium / high. "
    "The best checkpoint (epoch 2) achieves test macro F1 = <b>0.637</b>, beating Logistic "
    "Regression by +5.6pp. In-context personalization (K=3 same-user) improves val F1 by +1.5pp "
    "but per-user LoRA adapters showed zero gain (delta = 0.000).",
    body_style
))

status_data = [
    ["Component", "Status", "Test Macro F1"],
    ["LLM + LoRA (global)", "Done", "0.637"],
    ["In-context K=3 same-user", "Done", "0.629 (val best)"],
    ["Per-user LoRA adapters", "Done — no gain", "0.637 (delta=0)"],
    ["Logistic Regression baseline", "Done", "0.581"],
]
status_table = Table(status_data, colWidths=[2.8*inch, 1.8*inch, 1.8*inch])
status_table.setStyle(TableStyle([
    ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1a3a5c")),
    ("TEXTCOLOR", (0,0), (-1,0), colors.white),
    ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
    ("FONTSIZE", (0,0), (-1,-1), 9),
    ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#f0f4f8"), colors.white]),
    ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#bdc3c7")),
    ("ALIGN", (2,0), (2,-1), "CENTER"),
    ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
    ("TOPPADDING", (0,0), (-1,-1), 5),
    ("BOTTOMPADDING", (0,0), (-1,-1), 5),
]))
story.append(Spacer(1, 6))
story.append(status_table)
story.append(Spacer(1, 12))

# ── Tier 1 ─────────────────────────────────────────────────────────────────
story.append(tier_badge("▶  TIER 1 — Low Effort, High Novelty (Do These First)", "#1a5276"))
story.append(section_rule())

# 1
story.append(Paragraph("1. Cross-Skill Cascaded Prompting", h2_style))
story.append(Paragraph(
    "Concentration F1 = 0.59 is significantly lower than clarity/equanimity (0.65+). "
    "The three skills are correlated — a user who scores high on equanimity likely also "
    "scores higher on concentration. Instead of predicting each skill independently, "
    "predict the two easier skills first and inject those predictions as context for concentration.",
    body_style
))
story.append(Paragraph("Prompt structure:", label_style))
story.append(Paragraph(
    "[SESSION] Duration: 8m57s | Pre-scores: conc=3, clar=4, equa=3 ...\n"
    "[CONTEXT] Predicted clarity: medium. Predicted equanimity: high.\n"
    "[TASK] Given the session data and predicted skill context,\n"
    "predict concentration: low / medium / high",
    code_style
))
for b in [
    "Zero retraining required — prompt modification only",
    "Directly targets the hardest skill (concentration, F1=0.59)",
    "Novel for wearable/affective computing literature",
    "Ablation: independent vs. cascaded vs. oracle context",
]:
    story.append(Paragraph(f"• {b}", bullet_style))
story.append(Spacer(1, 8))

# 2
story.append(Paragraph("2. Temporal-Aware Retrieval for In-Context Learning", h2_style))
story.append(Paragraph(
    "The current K=3 retrieval uses cosine similarity on feature vectors — it finds similar "
    "sessions but ignores when they occurred. A user improving over 3 weeks is better "
    "predicted by recent sessions, not just similar ones. Replace with recency-weighted similarity:",
    body_style
))
story.append(Paragraph(
    "score(i)  =  cosine_similarity(i)  ×  exp(−λ × days_ago(i))",
    code_style
))
for b in [
    "Small code change in run_llm_incontext.py",
    "Ablate: cosine-only vs. recency-only vs. combined (sweep λ)",
    "Directly explains and fixes why K=3 hurts on test",
    "Framing: progress-aware in-context personalization",
]:
    story.append(Paragraph(f"• {b}", bullet_style))
story.append(Spacer(1, 8))

# 3
story.append(Paragraph("3. Chain-of-Thought (CoT) Rationale Generation", h2_style))
story.append(Paragraph(
    "Add structured intermediate reasoning before the final label prediction. "
    "Two variants to ablate:",
    body_style
))
story.append(Paragraph("Zero-shot CoT (no retraining):", label_style))
story.append(Paragraph(
    "[TASK] Think step by step about what the IMU signals indicate about\n"
    "the user's concentration, then predict: low / medium / high",
    code_style
))
story.append(Paragraph("Rationale-supervised CoT (fine-tune with rationale + label):", label_style))
story.append(Paragraph(
    "Reasoning: Low gyroscope variance suggests minimal head movement.\n"
    "Combined with sustained accelerometer magnitude, this indicates\n"
    "focused posture throughout the session.\n"
    "Answer: high",
    code_style
))
for b in [
    "Adds interpretability — critical for health/wellness applications",
    "Often improves accuracy on harder examples (concentration)",
    "Generate rationales from base Llama, then distill into LoRA fine-tuning",
    "Novel framing: physiological signal reasoning via LLM",
]:
    story.append(Paragraph(f"• {b}", bullet_style))

story.append(Spacer(1, 14))

# ── Tier 2 ─────────────────────────────────────────────────────────────────
story.append(tier_badge("▶  TIER 2 — Medium Effort, Strong Novelty", "#1e8449"))
story.append(section_rule())

# 4
story.append(Paragraph("4. Skill-Specific LoRA Adapters (Per-Skill, Not Per-User)", h2_style))
story.append(Paragraph(
    "Per-user adapters failed because users have too few sessions (avg 12.7). "
    "Per-skill adapters are feasible — you have 786 training examples per skill. "
    "Concentration may need a structurally different adapter than equanimity, since it "
    "correlates differently with IMU motion patterns.",
    body_style
))
for b in [
    "Train 3 LoRA adapters: concentration / clarity / equanimity",
    "Each adapter specializes on its skill's signal patterns",
    "Ablation: shared global adapter vs. skill-specific adapters",
    "Combine with cross-skill cascading for maximum effect",
]:
    story.append(Paragraph(f"• {b}", bullet_style))
story.append(Spacer(1, 8))

# 5
story.append(Paragraph("5. Contrastive Session Embeddings for Retrieval", h2_style))
story.append(Paragraph(
    "Current retrieval uses raw feature cosine similarity. Instead, use the LLM's own "
    "representation space for retrieval — extract the last-token embedding from the LoRA "
    "model and train a contrastive loss: sessions with the same label are pulled together, "
    "different labels pushed apart. Use these learned embeddings for K-NN retrieval at inference.",
    body_style
))
for b in [
    "Closes the loop: retrieval operates in LLM's own embedding space",
    "Framing: retrieval-augmented in-context learning with LLM-space alignment",
    "Likely improves retrieval quality over raw feature similarity",
    "Can be trained with a small contrastive head on top of frozen LoRA",
]:
    story.append(Paragraph(f"• {b}", bullet_style))

story.append(Spacer(1, 14))

# ── Tier 3 ─────────────────────────────────────────────────────────────────
story.append(tier_badge("▶  TIER 3 — Higher Effort, Highest Novelty", "#7d3c98"))
story.append(section_rule())

# 6
story.append(Paragraph("6. Raw IMU + LLM Dual Encoder", h2_style))
story.append(Paragraph(
    "Your 74 features are aggregate statistics — they lose temporal dynamics (rhythm, "
    "tremor, sustained vs. burst movement). A 1D-CNN processes the raw IMU time series "
    "and its embedding is fused with the LLM's last-token representation via cross-attention "
    "before the final classifier. This is the strongest signal processing contribution for ICASSP.",
    body_style
))
for b in [
    "1D-CNN on raw IMU (1026×6×512 time series) → temporal feature embedding",
    "Cross-attention fusion with LLM last-token representation",
    "Ablation: LLM-only vs. CNN-only vs. dual-encoder",
    "Requires raw IMU data — ~2 weeks effort",
    "Strongest technical contribution for ICASSP signal processing reviewers",
]:
    story.append(Paragraph(f"• {b}", bullet_style))

story.append(Spacer(1, 14))

# ── Recommended Combination ─────────────────────────────────────────────────
story.append(Paragraph("Recommended Combination for ICASSP Submission", h1_style))
story.append(section_rule())
story.append(Paragraph(
    "The tightest paper story combining feasibility and novelty:",
    body_style
))

combo_data = [
    ["Component", "Novelty Claim", "Est. F1 Gain", "Effort"],
    ["LLM + LoRA\n(existing)", "Strong IMU→LLM baseline", "F1 = 0.637", "Done"],
    ["Cross-skill cascading\n(Tier 1)", "Exploits skill correlation", "+2–4pp concentration", "1 day"],
    ["Temporal retrieval\n(Tier 1)", "Progress-aware personalization", "Fixes K=3 test drop", "1 day"],
    ["CoT rationale\n(Tier 1)", "Interpretable reasoning", "+1–2pp + explainability", "1–2 days"],
    ["Skill-specific LoRA\n(Tier 2)", "Task-specialized adaptation", "Ablation value", "2–3 days"],
]
combo_table = Table(combo_data, colWidths=[1.6*inch, 2.0*inch, 1.5*inch, 1.2*inch])
combo_table.setStyle(TableStyle([
    ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1a3a5c")),
    ("TEXTCOLOR", (0,0), (-1,0), colors.white),
    ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
    ("FONTSIZE", (0,0), (-1,-1), 8.5),
    ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#f0f4f8"), colors.white]),
    ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#bdc3c7")),
    ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
    ("TOPPADDING", (0,0), (-1,-1), 5),
    ("BOTTOMPADDING", (0,0), (-1,-1), 5),
]))
story.append(combo_table)
story.append(Spacer(1, 12))

story.append(Paragraph("ICASSP Paper Narrative", h2_style))
story.append(Paragraph(
    '"We introduce a structured LLM framework for mindfulness state prediction from wearable '
    'IMU data, with three novel components: (1) cross-skill cascaded prompting that exploits '
    'inter-skill correlation to improve concentration prediction, (2) temporal-aware in-context '
    'retrieval that models user progress rather than static similarity, and (3) chain-of-thought '
    'rationale generation for interpretable physiological signal reasoning. Together these '
    'components improve test macro F1 from 0.637 to X.XXX over a strong LoRA baseline, '
    'representing the first interpretable, personalized LLM system for IMU-based mindfulness assessment."',
    ParagraphStyle("Quote", parent=styles["Normal"], fontSize=10, leading=16,
                   leftIndent=20, rightIndent=20, spaceAfter=10,
                   textColor=colors.HexColor("#2c3e50"),
                   backColor=colors.HexColor("#eaf4fb"), borderPad=8)
))

story.append(Spacer(1, 8))
story.append(Paragraph("Immediate Next Steps", h2_style))
steps = [
    ("Week 1", "Cross-skill cascaded prompting — prompt change only, run evaluation"),
    ("Week 1", "Zero-shot CoT — prompt change only, compare vs. standard prompting"),
    ("Week 1–2", "Temporal-aware retrieval — modify run_llm_incontext.py, sweep λ"),
    ("Week 2–3", "Skill-specific LoRA — train 3 adapters, ablation vs. shared"),
    ("Week 3–4", "Contrastive session embeddings — train retrieval head on LoRA embeddings"),
    ("Optional", "Raw IMU dual encoder — if time permits, strongest ICASSP signal processing angle"),
]
for week, task in steps:
    story.append(Paragraph(
        f'<font color="#1a5276"><b>[{week}]</b></font>  {task}',
        ParagraphStyle("Step", parent=styles["Normal"], fontSize=10,
                       spaceAfter=5, leading=14, leftIndent=8)
    ))

story.append(Spacer(1, 16))
story.append(section_rule())
story.append(Paragraph(
    "Generated by WPI BashLab · May 2026",
    ParagraphStyle("Footer", parent=styles["Normal"], fontSize=8,
                   textColor=colors.HexColor("#95a5a6"), alignment=TA_CENTER)
))

doc.build(story)
print(f"PDF saved to: {OUTPUT}")
