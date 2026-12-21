"""Build a 7-8 page IEEE two-column conference report in Microsoft Word (.docx)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

EVAL_PATH = ROOT / "models" / "evaluation_results.json"
FIGURES_DIR = ROOT / "paper" / "figures"
OUT_DOCX = ROOT / "paper" / "IEEE_Spam_Detection_Report.docx"


def set_two_columns(section, num_cols: int = 2, space_twips: int = 340) -> None:
    sectPr = section._sectPr
    cols = sectPr.xpath("./w:cols")
    for c in cols:
        sectPr.remove(c)
    cols_el = parse_xml(
        f'<w:cols {nsdecls("w")} w:num="{num_cols}" w:space="{space_twips}"/>'
    )
    sectPr.append(cols_el)


def set_ieee_page_setup(section, num_cols: int = 2) -> None:
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)
    section.top_margin = Inches(0.60)
    section.bottom_margin = Inches(0.60)
    section.left_margin = Inches(0.58)
    section.right_margin = Inches(0.58)
    set_two_columns(section, num_cols=num_cols, space_twips=320 if num_cols == 2 else 0)


def set_cell_margins(cell, top=32, bottom=32, left=55, right=55) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def style_ieee_table(table, col_widths: list[float] | None = None) -> None:
    """Apply clean IEEE booktabs-style borders (top, header-bottom, table-bottom)."""
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)

    for r_idx, row in enumerate(table.rows):
        for c_idx, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=30, bottom=30, left=50, right=50)
            if col_widths and c_idx < len(col_widths):
                cell.width = Inches(col_widths[c_idx])
            if r_idx == 0:
                tcPr = cell._tc.get_or_add_tcPr()
                tcPr.append(
                    parse_xml(
                        f'<w:tcBorders {nsdecls("w")}>'
                        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
                        "</w:tcBorders>"
                    )
                )
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.04
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(8.0)
                    if r_idx == 0:
                        run.bold = True


def add_ieee_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text.upper())
    run.font.name = "Times New Roman"
    run.font.size = Pt(10)
    run.bold = False


def add_ieee_subheading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(4.5)
    p.paragraph_format.space_after = Pt(1.5)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(9.5)
    run.italic = True


def add_body_p(doc: Document, text: str, indent: bool = True) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.12
    if indent:
        p.paragraph_format.first_line_indent = Inches(0.15)
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(9.8)


def add_rich_p(doc: Document, segments: list[tuple[str, bool, bool]], indent: bool = True) -> None:
    """Add justified paragraph from (text, bold, italic) tuples."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.12
    if indent:
        p.paragraph_format.first_line_indent = Inches(0.15)
    for txt, is_bold, is_italic in segments:
        r = p.add_run(txt)
        r.font.name = "Times New Roman"
        r.font.size = Pt(9.8)
        r.bold = is_bold
        r.italic = is_italic


def add_bullet_p(doc: Document, lead: str, body: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Inches(0.20)
    p.paragraph_format.first_line_indent = Inches(-0.12)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.line_spacing = 1.10
    r_dot = p.add_run("\u2022  ")
    r_dot.font.name = "Times New Roman"
    r_dot.font.size = Pt(9.5)
    r_lead = p.add_run(lead)
    r_lead.font.name = "Times New Roman"
    r_lead.font.size = Pt(9.6)
    r_lead.bold = True
    r_body = p.add_run(body)
    r_body.font.name = "Times New Roman"
    r_body.font.size = Pt(9.6)


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(5)
    p_img.paragraph_format.space_after = Pt(2.5)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(5.5)
    p_cap.paragraph_format.line_spacing = 1.06
    r = p_cap.add_run(caption)
    r.font.name = "Times New Roman"
    r.font.size = Pt(8.5)


def add_table_caption(doc: Document, caption: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(caption.upper())
    r.font.name = "Times New Roman"
    r.font.size = Pt(8.2)


def add_page_number_footer(section) -> None:
    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p.add_run("")
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    r1._r.append(fldChar1)
    r1._r.append(instrText)
    r1._r.append(fldChar2)
    r1._r.append(fldChar3)
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(9)


def build_report(out_path: Path = OUT_DOCX) -> Path:
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    stats = eval_data["dataset_stats"]
    models = eval_data["models"]
    rf_top = list(eval_data["rf_feature_importances"].items())[:8]
    lr_top = list(eval_data["lr_coefficients"].items())[:8]

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10)

    # Page setup (US Letter, tight IEEE conference margins)
    sec0 = doc.sections[0]
    set_ieee_page_setup(sec0, num_cols=1)
    add_page_number_footer(sec0)

    # --- TITLE & AUTHOR BLOCK (1-column) ---
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(6)
    r_title = p_title.add_run(
        "An Agentic Spam Email Detection System Using Classical Machine Learning "
        "and LLM-Based Explanation via NVIDIA NIM"
    )
    r_title.font.name = "Times New Roman"
    r_title.font.size = Pt(19)

    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.space_before = Pt(0)
    p_auth.paragraph_format.space_after = Pt(1)
    r_auth = p_auth.add_run("Krishna J. Vadaria")
    r_auth.font.name = "Times New Roman"
    r_auth.font.size = Pt(11)
    r_auth.bold = True

    p_aff = doc.add_paragraph()
    p_aff.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_aff.paragraph_format.space_before = Pt(0)
    p_aff.paragraph_format.space_after = Pt(8)
    p_aff.paragraph_format.line_spacing = 1.08
    r_aff = p_aff.add_run(
        "Enrollment No. 92400103318\n"
        "Department of Computer Engineering\n"
        "Marwadi University, Rajkot, Gujarat, India"
    )
    r_aff.font.name = "Times New Roman"
    r_aff.font.size = Pt(9.2)
    r_aff.italic = True

    # --- TWO-COLUMN IEEE BODY ---
    sec_2col = doc.add_section(WD_SECTION.CONTINUOUS)
    set_ieee_page_setup(sec_2col, num_cols=2)

    # Abstract
    add_rich_p(
        doc,
        [
            ("Abstract\u2014", True, True),
            (
                "Classical supervised machine learning classifiers achieve high predictive accuracy on tabular email feature corpora such as the UCI Spambase dataset, yet standalone numerical predictors cannot directly process raw email text without an aligned feature-engineering pipeline and provide limited natural-language interpretability for end users. Conversely, large language models (LLMs) excel at semantic comprehension and interactive explanation, but incur higher latency and lack calibrated statistical grounding over historical corpus distributions. This paper presents an end-to-end hybrid agentic spam email detection system combining classical machine learning with NVIDIA NIM-hosted LLMs (meta/llama-3.1-8b-instruct). First, we audit and correct provenance and schema discrepancies in the corpus, correctly attributing it to the 1999 UCI Spambase dataset (4,601 raw instances, 57 numerical features), resolving the duplicated char_freq_openbracket naming defect into canonical char_freq_( and char_freq_[ columns, and removing 391 duplicate rows prior to stratified splitting to prevent data leakage. Across seven tuned classical classifiers evaluated via 5-fold stratified GridSearchCV, Random Forest achieves the strongest held-out test F1-score (0.9254), ROC-AUC (0.9888), and spam precision (0.9281), limiting false positives to 24 out of 506 legitimate emails. Second, we engineer a raw-text-to-57-feature extractor aligned with the exact UCI Spambase definitions, paired with strict Pydantic v2 validation schemas and a 26-test Pytest verification suite. Third, we wrap the winning model inside an NVIDIA NIM tool-calling agent equipped with classify_email and explain_prediction tools that generates schema-validated plain-English verdicts, computes an independent LLM second opinion for ML-vs-LLM comparison, and answers interactive follow-up questions inside a three-tab Streamlit application.",
                False,
                False,
            ),
        ],
        indent=False,
    )

    add_rich_p(
        doc,
        [
            ("Index Terms\u2014", True, True),
            (
                "Spam email detection, UCI Spambase, Random Forest, spam precision, explainable AI, NVIDIA NIM, tool-calling LLM agents, Pydantic validation.",
                False,
                False,
            ),
        ],
        indent=False,
    )

    # I. INTRODUCTION
    add_ieee_heading(doc, "I. Introduction")
    add_body_p(
        doc,
        "Unsolicited bulk email, commonly known as spam, remains one of the most pervasive vectors for credential phishing, financial fraud, malware distribution, and workplace productivity loss. Although automated filtering has been studied for over two decades, practical email security systems face a fundamentally asymmetric cost structure: a false negative (a spam message delivered to the inbox) is an annoyance easily dismissed by the user, whereas a false positive (a legitimate invoice, security alert, or personal message silently routed to a spam folder) can cause severe operational or financial harm. Consequently, high-precision classification of the spam class is critical for user trust.",
        indent=False,
    )
    add_body_p(
        doc,
        "Classical supervised machine learning algorithms trained on engineered tabular features offer deterministic, millisecond-latency inference and calibrated probability estimates. However, turning an offline tabular classifier trained on the UCI Spambase dataset [1] into a practical interactive application introduces two substantial engineering gaps. First, Spambase contains 57 numerical frequency and capitalization ratios rather than raw email strings; classifying a real email pasted by a user requires an exact text-to-feature extraction module that reproduces the original 1999 feature formulas without skewing distributions. Second, a numeric probability score alone (for example, 0.94 spam probability) fails to tell a human analyst which lexical or formatting cues triggered the alert, nor does it allow the user to ask follow-up questions about ambiguous messages.",
    )
    add_body_p(
        doc,
        "To bridge classical statistical classification and modern conversational interpretability, we present a validated, agent-powered spam detection system. Our work makes four principal contributions:",
    )
    add_bullet_p(
        doc,
        "Dataset Provenance Audit and Schema Repair: ",
        "We verify that the underlying corpus is the UCI Spambase dataset (Hopkins et al., Hewlett-Packard Labs, 1999) [1] rather than SpamAssassin, resolve the 56-column README defect by mapping distinct char_freq_( and char_freq_[ attributes across all 57 features, and remove 391 exact duplicate rows prior to data splitting.",
    )
    add_bullet_p(
        doc,
        "Aligned Raw-Text Feature Extractor: ",
        "We engineer src/features.py to convert arbitrary raw email text into the canonical 57 Spambase numerical features using exact word-tokenization, character-percentage, and uppercase run-length formulas.",
    )
    add_bullet_p(
        doc,
        "Precision-Focused Multi-Model Benchmarking: ",
        "We systematically evaluate seven classical classifiers (Logistic Regression, Decision Tree, Gaussian Naive Bayes, Multinomial Naive Bayes, K-Nearest Neighbors, Random Forest, and Gradient Boosting) via 5-fold stratified GridSearchCV inside leakage-free pipelines.",
    )
    add_bullet_p(
        doc,
        "NVIDIA NIM Agentic Layer with Pydantic Contracts: ",
        "We integrate an NVIDIA NIM-hosted Llama 3.1 8B Instruct agent that invokes classify_email and explain_prediction tools, validates every input and output with Pydantic v2, provides an independent LLM second opinion, and powers a three-tab Streamlit dashboard verified by 26 Pytest cases.",
    )

    # II. RELATED WORK
    add_ieee_heading(doc, "II. Related Work")
    add_body_p(
        doc,
        "Foundational spam filtering literature has extensively benchmarked probabilistic, linear, instance-based, and tree-ensemble methods [5], [6]. Naive Bayes variants (Multinomial and Gaussian) remain classic textbook baselines because they train rapidly and achieve high recall on promotional vocabulary, yet their conditional independence assumption degrades precision when correlated spam tokens co-occur in legitimate marketing or technical emails. Support vector and regularized linear models such as Logistic Regression provide interpretable feature weights, while ensemble algorithms\u2014notably Breiman's Random Forest [2] and Friedman's Gradient Boosting [3]\u2014capture nonlinear feature interactions and threshold effects across skewed lexical ratios.",
        indent=False,
    )
    add_body_p(
        doc,
        "In recent years, instruction-tuned large language models such as the Llama 3 family [7] and tool-augmented reasoning frameworks such as ReAct [8] have enabled AI systems to combine parametric language understanding with deterministic external tools. Rather than asking an LLM to invent spam probabilities directly from text\u2014which suffers from uncalibrated confidence and inconsistency\u2014tool-calling architectures invoke a trained classical classifier as an authoritative oracle, then synthesize natural-language explanations and semantic second opinions grounded in real feature attributions.",
    )

    # III. DATASET & PREPROCESSING
    add_ieee_heading(doc, "III. Dataset & Preprocessing")
    add_ieee_subheading(doc, "A. Provenance Verification and Header Correction")
    add_body_p(
        doc,
        "A critical preliminary finding during exploratory inspection is that informal course READMEs often misattribute this dataset to SpamAssassin. Examination of the 48 word-frequency columns reveals domain-specific tokens including word_freq_george (HP Labs researcher George Forman), word_freq_hp, word_freq_hpl, word_freq_650 (the Palo Alto, California area code), and word_freq_1999. These markers uniquely identify the corpus as the UCI Spambase dataset collected at Hewlett-Packard Labs in 1999 [1].",
        indent=False,
    )
    add_body_p(
        doc,
        "In addition, informal documentation frequently lists only 56 features and repeats char_freq_openbracket twice. Cross-checking the official spambase.names specification confirms 57 continuous features starting with word_freq_make and ending with capital_run_length_total, where the six special character frequencies correspond to ';', '(', '[', '!', '$', and '#'. We encode this canonical ordering in src/constants.py and generate a clean headered dataset at data/spambase.csv.",
    )

    add_ieee_subheading(doc, "B. Exploratory Data Analysis and Deduplication")
    add_body_p(
        doc,
        f"Loading the raw corpus reveals {stats['raw_rows']:,} instances across {stats['num_features']} features and 1 binary target (spam), with {stats['null_values']} missing values. The raw class balance is {stats['raw_spam_count']:,} spam ({stats['raw_spam_pct']:.2f}%) and {stats['raw_ham_count']:,} ham ({stats['raw_ham_pct']:.2f}%). However, exact-row duplicate analysis identifies {stats['duplicate_rows_dropped']:,} duplicate rows. Leaving duplicates intact risks train/test leakage if identical records appear in both partitions. Dropping duplicates prior to splitting yields {stats['clean_rows']:,} unique instances: {stats['clean_spam_count']:,} spam ({stats['clean_spam_pct']:.2f}%) and {stats['clean_ham_count']:,} ham ({stats['clean_ham_pct']:.2f}%).",
        indent=False,
    )

    add_table_caption(doc, "Table I: UCI Spambase Dataset Audit and Stratified Split Summary")
    t1 = doc.add_table(rows=7, cols=2)
    t1_rows = [
        ("Audit Metric", "Observed Value"),
        ("Raw Dataset Shape", f"{stats['raw_rows']:,} rows x 58 columns (57 features + target)"),
        ("Missing / Null Values", f"{stats['null_values']}"),
        ("Exact Duplicate Rows Dropped", f"{stats['duplicate_rows_dropped']:,}"),
        ("Clean Deduplicated Instances", f"{stats['clean_rows']:,} ({stats['clean_spam_count']:,} spam [39.88%], {stats['clean_ham_count']:,} ham [60.12%])"),
        ("Training Split (80% Stratified)", f"{stats['train_rows']:,} rows ({stats['train_spam_count']:,} spam)"),
        ("Test Split (20% Stratified)", f"{stats['test_rows']:,} rows ({stats['test_spam_count']:,} spam)"),
    ]
    for r_i, (k, v) in enumerate(t1_rows):
        t1.cell(r_i, 0).text = k
        t1.cell(r_i, 1).text = v
    style_ieee_table(t1, [1.55, 1.85])

    add_figure(
        doc,
        FIGURES_DIR / "eda_overview.png",
        "Fig. 1. Deduplicated class distribution (left) and mean values of top separating features across ham and spam emails (right).",
        width_in=3.28,
    )
    add_figure(
        doc,
        FIGURES_DIR / "capital_run_boxplots.png",
        "Fig. 2. Box plots of log(1+x)-transformed capital-run-length features comparing ham and spam emails.",
        width_in=3.28,
    )
    add_figure(
        doc,
        FIGURES_DIR / "correlation_heatmap.png",
        "Fig. 3. Pearson correlation heatmap of the top 12 features most strongly correlated with the spam target.",
        width_in=3.15,
    )

    add_body_p(
        doc,
        "As shown in Figs. 1\u20133, spam messages exhibit substantially higher mean frequencies for char_freq_$ (0.174% vs. 0.012% in ham), char_freq_! (0.514% vs. 0.110%), word_freq_free, and word_freq_remove, alongside pronounced elevation in all three capital-run-length attributes. Conversely, word_freq_hp and word_freq_hpl display strong negative correlation with spam (-0.27 and -0.24, respectively).",
    )

    add_ieee_subheading(doc, "C. Skew Correction and Leakage-Free Pipeline")
    add_body_p(
        doc,
        "Because capital_run_length_average, capital_run_length_longest, and capital_run_length_total span multiple orders of magnitude with severe positive skew, we apply np.log1p selectively to these three columns via a scikit-learn [4] ColumnTransformer while passing the 54 bounded percentage features through unchanged. For scale-sensitive classifiers (Logistic Regression, Gaussian Naive Bayes, and K-Nearest Neighbors), StandardScaler follows inside the scikit-learn Pipeline so scaling parameters are fit exclusively on training folds during cross-validation. Multinomial Naive Bayes receives the non-negative log1p-transformed features directly without mean-centering. Finally, we split the deduplicated corpus using an 80/20 stratified split (stratify=y, random_state=42).",
        indent=False,
    )

    # IV. METHODOLOGY & SYSTEM ARCHITECTURE
    add_ieee_heading(doc, "IV. Methodology & System Architecture")
    add_ieee_subheading(doc, "A. End-to-End Hybrid Architecture")
    add_body_p(
        doc,
        "Fig. 4 depicts the end-to-end architecture of the deployed system. A user submits raw email text through the Streamlit interface (or directly via Python API). The text passes through EmailInput validation, the 57-feature extractor, and SpambaseFeatures schema verification before entering the serialized Random Forest pipeline. The prediction module returns calibrated spam/ham probabilities and ranked local feature contributions, which are exposed as tools to the NVIDIA NIM Llama 3.1 agent.",
        indent=False,
    )

    # Span full width for system architecture diagram
    sec_arch = doc.add_section(WD_SECTION.CONTINUOUS)
    set_ieee_page_setup(sec_arch, num_cols=1)
    add_figure(
        doc,
        FIGURES_DIR / "system_architecture.png",
        "Fig. 4. End-to-end hybrid architecture connecting raw email ingestion, 57-feature extraction, Pydantic v2 contracts, Random Forest classification, and NVIDIA NIM tool calling.",
        width_in=6.8,
    )

    sec_body2 = doc.add_section(WD_SECTION.CONTINUOUS)
    set_ieee_page_setup(sec_body2, num_cols=2)

    add_ieee_subheading(doc, "B. Raw-Text-to-57-Feature Extractor")
    add_body_p(
        doc,
        "Bridging tabular Spambase models with arbitrary user-pasted emails requires replicating the exact extraction rules documented in spambase.names. Given validated raw email text T, src/features.py tokenizes alphanumeric words case-insensitively using regular expression [a-zA-Z0-9]+ to obtain N_words total words, counts special characters over N_chars total characters, and extracts uninterrupted uppercase sequences via [A-Z]+:",
        indent=False,
    )
    add_rich_p(
        doc,
        [
            ("word_freq_w = 100 * count(w) / N_words", False, True),
            ("   |   ", False, False),
            ("char_freq_c = 100 * count(c) / N_chars     (1)", False, True),
        ],
        indent=False,
    )
    add_body_p(
        doc,
        "If an email contains uppercase runs R = [r_1, ..., r_k], capital_run_length_average equals mean(R), capital_run_length_longest equals max(R), and capital_run_length_total equals sum(R) (defaulting safely to 0.0 when no uppercase characters appear). Table II summarizes the canonical feature groups.",
    )

    add_table_caption(doc, "Table II: Canonical 57-Feature Extractor Taxonomy")
    t2 = doc.add_table(rows=4, cols=3)
    t2_rows = [
        ("Feature Group", "Count", "Representative Features & Bounds"),
        ("word_freq_<word>", "48", "make, remove, free, money, credit, hp, george, 1999 [0, 100]%"),
        ("char_freq_<char>", "6", "semicolon ';', '(', '[', '!', '$', '#' [0, 100]%"),
        ("capital_run_length_*", "3", "average, longest, total uppercase run length >= 0"),
    ]
    for r_i, row_vals in enumerate(t2_rows):
        for c_i, val in enumerate(row_vals):
            t2.cell(r_i, c_i).text = val
    style_ieee_table(t2, [1.2, 0.45, 1.75])

    add_ieee_subheading(doc, "C. Classical Model Selection and Tuning")
    add_body_p(
        doc,
        "We evaluate seven model families covering linear, tree-based, probabilistic, instance-based, and ensemble learning. Hyperparameters are tuned via 5-fold StratifiedKFold GridSearchCV refitting on F1-score while recording CV accuracy, spam precision, recall, F1, and ROC-AUC. Table III documents each model's search grid and selected optimal parameters.",
        indent=False,
    )

    add_table_caption(doc, "Table III: 5-Fold GridSearchCV Spaces & Optimal Hyperparameters")
    t3 = doc.add_table(rows=len(models) + 1, cols=3)
    t3.cell(0, 0).text = "Model"
    t3.cell(0, 1).text = "Scale"
    t3.cell(0, 2).text = "Selected Best Hyperparameters"
    scale_map = {
        "Logistic Regression": "Yes",
        "Decision Tree": "No",
        "Gaussian Naive Bayes": "Yes",
        "Multinomial Naive Bayes": "No (log1p)",
        "K-Nearest Neighbors": "Yes",
        "Random Forest": "No",
        "Gradient Boosting": "No",
    }
    for idx, m in enumerate(models, start=1):
        t3.cell(idx, 0).text = m["model"]
        t3.cell(idx, 1).text = scale_map[m["model"]]
        params_str = ", ".join(f"{k}={v}" for k, v in m["best_params"].items())
        t3.cell(idx, 2).text = params_str
    style_ieee_table(t3, [1.25, 0.55, 1.6])

    add_ieee_subheading(doc, "D. Engineering Layer: Pydantic v2 and Pytest")
    add_body_p(
        doc,
        "All boundaries between raw user text, ML inference, and LLM outputs are enforced with strict Pydantic v2 models in src/schemas.py: EmailInput strips and rejects empty or oversized (>200,000 char) inputs; SpambaseFeatures enforces finite non-negative floats with [0, 100] bounds on all 54 frequency ratios, accepts canonical UCI symbols via AliasChoices (e.g., char_freq_$ and char_freq_dollar), and sets extra='forbid'; PredictionResult, AgentAnalysisResponse, and FollowUpResponse guarantee structured, type-safe outputs.",
        indent=False,
    )
    add_body_p(
        doc,
        "To ensure reliability across refactoring and model updates, we build a 26-test Pytest suite (Table IV) covering exact feature-extraction arithmetic, boundary rejection (NaN, Inf, negative values, extra fields), model loading, spam/ham inference, a minimum test-set sanity check (F1 >= 0.90 and spam precision >= 0.90), and the agent tool-calling loop.",
    )

    add_table_caption(doc, "Table IV: Pytest Verification Suite Coverage (26 Passed)")
    t4 = doc.add_table(rows=5, cols=3)
    t4_rows = [
        ("Test Module", "Cases", "Verified Contracts"),
        ("test_features.py", "7", "57-key order, word/char %, cap-run math, empty rejection"),
        ("test_schemas.py", "12", "Canonical aliases, NaN/Inf/negative rejection, JSON schemas"),
        ("test_model_and_predict.py", "4", "Joblib load, spam vs. ham inference, F1 >= 0.90 & Prec >= 0.90"),
        ("test_agent.py", "3", "Tool dispatch, mocked NIM 2-turn loop, offline fallback"),
    ]
    for r_i, row_vals in enumerate(t4_rows):
        for c_i, val in enumerate(row_vals):
            t4.cell(r_i, c_i).text = val
    style_ieee_table(t4, [1.2, 0.45, 1.75])

    add_ieee_subheading(doc, "E. NVIDIA NIM Tool-Calling Agent & Streamlit UI")
    add_body_p(
        doc,
        "In src/agent.py, SpamExplanationAgent connects to NVIDIA NIM (https://integrate.api.nvidia.com/v1, defaulting to meta/llama-3.1-8b-instruct) using the OpenAI-compatible SDK with two registered tools: classify_email(email_text) and explain_prediction(email_text, top_k). Local per-email contributions in src/predict.py weight each feature's standardized deviation from the training ham/spam midpoint by its Random Forest Gini importance and class direction (+ for spam, - for ham).",
        indent=False,
    )
    add_body_p(
        doc,
        "Upon receiving tool outputs and reading the raw email text, the LLM emits a JSON object validated into AgentAnalysisResponse containing: (i) a plain-English verdict citing top triggers, (ii) an independent LLM second opinion (label, confidence, reasoning), and (iii) ML-vs-LLM agreement status. Users can also ask follow-up questions grounded in extracted features via answer_followup(). When no NVIDIA_API_KEY is supplied, a deterministic offline fallback ensures uninterrupted operation. All capabilities are exposed in app.py across three tabs: Email Analyzer & AI Agent, Model Comparison Dashboard, and Dataset Explorer (EDA).",
    )

    # V. EXPERIMENTAL RESULTS
    add_ieee_heading(doc, "V. Experimental Results")
    add_ieee_subheading(doc, "A. Model Comparison and Precision Analysis")
    add_body_p(
        doc,
        "Table V reports 5-fold cross-validation F1 and held-out stratified test-set performance across all seven tuned classifiers on the 842 test emails (336 spam, 506 ham). Random Forest achieves the highest test accuracy (0.9406), spam precision (0.9281), F1-score (0.9254), and ROC-AUC (0.9888). Gradient Boosting performs nearly identically (F1 = 0.9238, AUC = 0.9856), while Logistic Regression provides a competitive linear baseline (F1 = 0.9222, precision = 0.9277).",
        indent=False,
    )

    # Full-width Table V + Confusion Matrices
    sec_res = doc.add_section(WD_SECTION.CONTINUOUS)
    set_ieee_page_setup(sec_res, num_cols=1)

    add_table_caption(doc, "Table V: 5-Fold Cross-Validation and Stratified Test Set Results (842 Test Emails)")
    t5 = doc.add_table(rows=len(models) + 1, cols=8)
    headers5 = ["Model", "CV F1", "Accuracy", "Spam Prec.", "Recall", "F1-Score", "ROC-AUC", "FP / FN"]
    for c_i, h in enumerate(headers5):
        t5.cell(0, c_i).text = h
    for r_i, m in enumerate(models, start=1):
        cm = m["confusion_matrix"]
        fp, fn = cm[0][1], cm[1][0]
        vals = [
            m["model"],
            f"{m['cv_f1_mean']:.4f}",
            f"{m['accuracy']:.4f}",
            f"{m['precision']:.4f}",
            f"{m['recall']:.4f}",
            f"{m['f1']:.4f}",
            f"{m['roc_auc']:.4f}",
            f"{fp} / {fn}",
        ]
        for c_i, v in enumerate(vals):
            t5.cell(r_i, c_i).text = v
            if r_i == 1:
                for run in t5.cell(r_i, c_i).paragraphs[0].runs:
                    run.bold = True
    style_ieee_table(t5, [1.65, 0.72, 0.75, 0.85, 0.72, 0.75, 0.78, 0.78])

    add_figure(
        doc,
        FIGURES_DIR / "confusion_matrices.png",
        "Fig. 6. Test-set confusion matrices comparing Random Forest, Gradient Boosting, Logistic Regression, and Multinomial Naive Bayes.",
        width_in=7.0,
    )

    sec_body3 = doc.add_section(WD_SECTION.CONTINUOUS)
    set_ieee_page_setup(sec_body3, num_cols=2)

    add_figure(
        doc,
        FIGURES_DIR / "roc_curves.png",
        "Fig. 5. Receiver Operating Characteristic (ROC) curves for all seven tuned classifiers on the stratified 20% test set.",
        width_in=3.28,
    )

    add_body_p(
        doc,
        "Crucially, Fig. 5 and Fig. 6 highlight the precision-recall trade-off across model families. Random Forest, Gradient Boosting, and Logistic Regression each limit false positives to just 24 out of 506 legitimate emails (4.74% false positive rate). By contrast, Multinomial Naive Bayes (recall 0.9673) and Gaussian Naive Bayes (recall 0.9554) flag 102 and 136 legitimate emails as spam, respectively, dropping spam precision to 0.7611 and 0.7024. Under our precision-focused operational criterion, Random Forest offers the optimal balance.",
        indent=False,
    )

    add_ieee_subheading(doc, "B. Feature Importance and Interpretability")
    add_body_p(
        doc,
        "Fig. 7 compares global Random Forest Gini importances against Logistic Regression standardized coefficients. Top Random Forest splitters are char_freq_! (0.1143), word_freq_free (0.0849), capital_run_length_average (0.0799), char_freq_$ (0.0795), word_freq_remove (0.0718), capital_run_length_longest (0.0570), word_freq_your (0.0553), and word_freq_hp (0.0464). Logistic Regression coefficients clarify sign direction: word_freq_george (-3.7296), word_freq_hp (-2.7343), word_freq_edu (-1.4232), and word_freq_meeting (-1.2909) strongly pull toward ham, whereas char_freq_$ (+0.9550) and word_freq_remove (+0.9197) pull toward spam.",
        indent=False,
    )

    sec_imp = doc.add_section(WD_SECTION.CONTINUOUS)
    set_ieee_page_setup(sec_imp, num_cols=1)
    add_figure(
        doc,
        FIGURES_DIR / "feature_importance.png",
        "Fig. 7. Top 12 Random Forest Gini feature importances (left) and top 12 Logistic Regression standardized coefficients (right; red = spam, blue = ham).",
        width_in=6.8,
    )

    sec_body4 = doc.add_section(WD_SECTION.CONTINUOUS)
    set_ieee_page_setup(sec_body4, num_cols=2)

    # VI. DISCUSSION
    add_ieee_heading(doc, "VI. Discussion")
    add_ieee_subheading(doc, "A. Classical ML vs. LLM Second Opinion")
    add_body_p(
        doc,
        "Combining classical ML with an NVIDIA NIM LLM agent reveals complementary strengths (Table VI). Random Forest scores an email in milliseconds with deterministic repeatability and statistically calibrated probabilities. However, its 57-feature representation cannot inspect word order, syntactic spoofing, or novel phishing tropes lacking classic trigger words like 'free' or '$'. Conversely, Llama 3.1 8B Instruct comprehends semantic intent and persuasion tactics directly from raw prose, while tool calling anchors its plain-English explanation to verified feature measurements rather than ungrounded guesses.",
        indent=False,
    )

    add_table_caption(doc, "Table VI: Classical ML vs. NVIDIA NIM LLM Comparison")
    t6 = doc.add_table(rows=6, cols=3)
    t6_rows = [
        ("Dimension", "Random Forest (ML)", "Llama 3.1 8B (NIM Agent)"),
        ("Inference Latency", "~1\u20135 ms (local CPU)", "~300\u20131,200 ms (API)"),
        ("Signal Scope", "57 fixed lexical/cap features", "Full semantic & syntactic context"),
        ("Probability Calibration", "Statistically calibrated", "Heuristic confidence only"),
        ("Explainability", "Gini & local z-scores", "Natural-language Q&A & verdict"),
        ("2026 Phishing Adaptability", "Sensitive to 1999 tokens", "Strong zero-shot generalization"),
    ]
    for r_i, row_vals in enumerate(t6_rows):
        for c_i, val in enumerate(row_vals):
            t6.cell(r_i, c_i).text = val
    style_ieee_table(t6, [1.05, 1.15, 1.2])

    add_ieee_subheading(doc, "B. Temporal Domain Drift and Limitations")
    add_body_p(
        doc,
        "A key finding from Logistic Regression coefficient inspection is temporal and institutional domain drift. Because UCI Spambase originates from 1999 Hewlett-Packard Labs inboxes, benign indicators carry disproportionately large negative weights (word_freq_george = -3.7296, word_freq_hp = -2.7343, word_freq_1999). Modern legitimate emails rarely mention 'george', 'hp', or 'telnet', which can elevate baseline ML spam probabilities on terse contemporary messages. Surfacing both the ML probability and the LLM second opinion side by side lets human reviewers immediately catch such domain-shift edge cases.",
        indent=False,
    )
    add_body_p(
        doc,
        "Furthermore, the 57-feature extractor processes plain text rather than MIME HTML trees or sender SPF/DKIM headers. Future production integration can augment these lexical signals with header authentication metadata and lightweight transformer embeddings.",
    )

    # VII. CONCLUSION & FUTURE WORK
    add_ieee_heading(doc, "VII. Conclusion & Future Work")
    add_body_p(
        doc,
        "This paper presented an end-to-end agentic spam email detection system built upon a properly attributed, deduplicated UCI Spambase pipeline. After removing 391 duplicate rows and applying log1p skew correction and stratified 80/20 splitting, Random Forest achieved 94.06% test accuracy, 0.9281 spam precision, 0.9254 F1-score, and 0.9888 ROC-AUC across seven tuned classical models. Wrapped with a 57-feature raw-text extractor, strict Pydantic v2 validation, 26 passing Pytest checks, a three-tab Streamlit interface, and an NVIDIA NIM tool-calling explanation agent, the system delivers both statistical rigor and human-centered transparency.",
        indent=False,
    )
    add_body_p(
        doc,
        "Future work will benchmark ML-vs-LLM agreement rates on modern phishing and spear-phishing corpora, explore precision-constrained threshold tuning for enterprise mail gateways, and fuse dense contextual embeddings with classical Spambase features.",
    )

    # REFERENCES
    add_ieee_heading(doc, "References")
    refs = [
        "[1] M. Hopkins, E. Reeber, G. Forman, and J. Suermondt, \"Spambase Dataset,\" UCI Machine Learning Repository, Hewlett-Packard Labs, Palo Alto, CA, 1999.",
        "[2] L. Breiman, \"Random Forests,\" Machine Learning, vol. 45, no. 1, pp. 5\u201332, 2001.",
        "[3] J. H. Friedman, \"Greedy Function Approximation: A Gradient Boosting Machine,\" Annals of Statistics, vol. 29, no. 5, pp. 1189\u20131232, 2001.",
        "[4] F. Pedregosa et al., \"Scikit-learn: Machine Learning in Python,\" J. Mach. Learn. Res., vol. 12, pp. 2825\u20132830, 2011.",
        "[5] T. S. Guzella and W. M. Caminhas, \"A Review of Machine Learning Approaches to Spam Filtering,\" Expert Systems with Applications, vol. 36, no. 7, pp. 10206\u201310222, 2009.",
        "[6] E. G. Dada et al., \"Machine Learning for Email Spam Filtering: Review, Approaches and Open Research Problems,\" Heliyon, vol. 5, no. 6, p. e01802, 2019.",
        "[7] A. Dubey et al., \"The Llama 3 Herd of Models,\" arXiv preprint arXiv:2407.21783, 2024.",
        "[8] S. Yao et al., \"ReAct: Synergizing Reasoning and Acting in Language Models,\" in Proc. ICLR, 2023.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Inches(0.24)
        p.paragraph_format.first_line_indent = Inches(-0.24)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2.5)
        p.paragraph_format.line_spacing = 1.08
        r = p.add_run(ref)
        r.font.name = "Times New Roman"
        r.font.size = Pt(8.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path


if __name__ == "__main__":
    path = build_report()
    print(f"Saved Word report to: {path}")
