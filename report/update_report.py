"""Update the supplied five-page report while preserving its original layout.

The input is kept intact. New figures are embedded from the versioned PNGs;
the statistical tables and original Linux measurements are retained.
"""
import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

import pymupdf as fitz
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Preformatted, Table, TableStyle


ROOT = Path(__file__).resolve().parent.parent
MANIFEST = Path(__file__).with_name("recorded_results.json")
BASE = "https://github.com/Ella230221/Data-analysis-project-Weather-and-road-surface-conditions-associated-with-fatal-collision-outcomes"
STYLES = {
    "body": ParagraphStyle("body", fontName="Times-Roman", fontSize=10, leading=12,
                           alignment=TA_JUSTIFY, spaceAfter=7),
    "caption": ParagraphStyle("caption", fontName="Times-Roman", fontSize=8,
                              leading=9.5, alignment=TA_LEFT, spaceAfter=0),
    "abstract": ParagraphStyle("abstract", fontName="Times-Bold", fontSize=9,
                               leading=11, alignment=TA_JUSTIFY, spaceAfter=0),
    "table": ParagraphStyle("table", fontName="Times-Roman", fontSize=8, leading=9.6),
    "heading": ParagraphStyle("heading", fontName="Times-Roman", fontSize=10,
                              leading=12, alignment=TA_CENTER, spaceAfter=7),
    "reference": ParagraphStyle("reference", fontName="Times-Roman", fontSize=8,
                                leading=9.5, spaceAfter=7, splitLongWords=True),
    "code": ParagraphStyle("code", fontName="Courier", fontSize=7, leading=9,
                           spaceAfter=7),
}


def link(url, label=None):
    return f'<link href="{escape(url)}">{escape(label or url)}</link>'


def remove(page, rect, graphics=0):
    page.add_redact_annot(fitz.Rect(rect), fill=(1, 1, 1))
    page.apply_redactions(images=2, graphics=graphics)


def overlay(page, rect, flowables):
    """Draw paragraphs in a fixed area and raise an error if they do not fit."""
    rect = fitz.Rect(rect)
    buffer = BytesIO()
    layer = canvas.Canvas(buffer, pagesize=(page.rect.width, page.rect.height))
    y = rect.y0
    for item in flowables:
        width, height = item.wrap(rect.width, rect.height)
        if y + height > rect.y1 + .01:
            raise ValueError(f"Page {page.number + 1}: content exceeds {rect}: {y + height:.2f}")
        item.drawOn(layer, rect.x0, page.rect.height-y-height)
        y += height + item.getSpaceAfter()
    layer.save()
    with fitz.open(stream=buffer.getvalue(), filetype="pdf") as drawn:
        page.show_pdf_page(page.rect, drawn, 0)
        for annotation in drawn[0].get_links():
            if annotation.get('kind') == fitz.LINK_URI:
                page.insert_link({'kind': fitz.LINK_URI, 'from': annotation['from'],
                                  'uri': annotation['uri']})
    return y


def para(text, style="body"):
    return Paragraph(text, STYLES[style])


def figure(page, old_rect, new_rect, name):
    remove(page, old_rect)
    page.insert_image(fitz.Rect(new_rect), filename=str(ROOT / "results" / f"{name}.png"),
                      keep_proportion=True)


def validate_recorded_results(results_dir=None):
    """Check that the report data and PNGs match the saved results."""
    directory = Path(results_dir) if results_dir is not None else ROOT / "results"
    manifest = json.loads(MANIFEST.read_text())
    errors = []
    for filename, expected in manifest["artifact_sha256"].items():
        path = directory / filename
        if not path.is_file():
            errors.append(f"Missing recorded artifact: {filename}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            errors.append(f"Recorded artifact differs: {filename}")
    for filename, expected in manifest["figure_inputs"].items():
        path = directory / filename
        if not path.is_file():
            errors.append(f"Missing recorded figure: {filename}")
            continue
        try:
            with Image.open(path) as image:
                provenance = json.loads(image.info.get("Description") or "{}")
                if (image.format != "PNG" or not isinstance(provenance, dict)
                        or provenance.get("artifact_sha256") != expected):
                    errors.append(f"Figure inputs do not match the recorded run: {filename}")
                image.verify()
        except (ValueError, SyntaxError, OSError) as error:
            errors.append(f"Cannot verify figure {filename}: {error}")
    if errors:
        raise ValueError(
            "Report build stopped: the fixed report requires its original recorded results.\n"
            + "\n".join(errors)
            + "\nKeep fresh runs in verification_results/. Restore the recorded results/ files; "
              "redraw a missing or outdated figure only from those recorded artifacts."
        )


def update(source, output):
    if source.resolve() == output.resolve():
        raise ValueError("Choose a new output path; the source report must be preserved.")
    validate_recorded_results()
    doc = fitz.open(source)
    if len(doc) != 5 or "Weather and Road Surface Conditions Associated" not in doc[0].get_text():
        raise ValueError("This updater expects the original five-page Canadian road safety report.")
    if "This report uses commit c89ca66437c6" not in doc[4].get_text():
        raise ValueError("Use the original report as --source, not an already updated copy.")

    # Update the abstract within its original text box.
    region = (45, 157.5, 298, 225)
    remove(doc[0], region)
    overlay(doc[0], region, [para(
        "<i>Abstract-</i> Among 105,782 recorded collisions, 1,623 (1.53%) were fatal. "
        "Several winter weather and surface categories had lower fatal shares than clear weather "
        "and dry roads. Adding weather and surface changed held-out average precision from "
        "0.0284 to 0.0300; this small gain did not persist in the known-code sensitivity analysis.",
        "abstract")])

    # Wrap long table entries within the left column.
    region = (45, 518, 298, 640)
    remove(doc[0], (44.5, 516.5, 298, 640), graphics=2)
    data = [
        [para("<b>Data audit</b>", "table"), para("<b>Observed count</b>", "table")],
        [para("Raw rows and fields", "table"), para("272,301 rows; 23 fields", "table")],
        [para("Fully identical source rows", "table"), para("401", "table")],
        [para("Unique collision keys and eligible collisions", "table"),
         para("105,782 keys;<br/>105,782 eligible", "table")],
        [para("Fatal and non-fatal injury collisions", "table"),
         para("1,623 fatal;<br/>104,159 non-fatal injury", "table")],
    ]
    table = Table(data, colWidths=[126, 126])
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEABOVE", (0, 0), (-1, 0), .6, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), .4, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), .6, colors.black),
    ]))
    overlay(doc[0], region, [table])

    figure(doc[1], (45, 71, 567, 286.83), (45, 71, 567, 286.83), "environment")
    region = (45, 288, 568, 318)
    remove(doc[1], region)
    overlay(doc[1], region, [para(
        "Fig. 1. Fatal shares and 95% Wilson confidence intervals among recorded injury/fatal "
        "collisions. Labels show n; the dashed line marks the overall share (1.53%). Standard "
        "categories with n &gt;= 100 are shown; all categories remain in environment.csv.", "caption")])
    region = (45, 472.5, 298, 558)
    remove(doc[1], region)
    overlay(doc[1], region, [para(
        "Debris had a higher observed fatal share (17/473, 3.59%), with a wider interval than dry "
        "roads. Muddy, oil and flooded surfaces each had fewer than 100 collisions, so their rates "
        "are too imprecise to rank confidently. The unknown-weather and unknown-surface groups "
        "had fatal shares of 2.99% and 3.62%. These rates need cautious interpretation because "
        "the environmental conditions were not known.")])
    region = (315, 440.5, 568, 538)
    remove(doc[1], region)
    overlay(doc[1], region, [para(
        "M0 assigned the training fatal prevalence. M1 used the four controls; M2 added weather "
        "and road surface. Both logistic models used one-hot encoding and L2 regularization. "
        "Five-fold training-only cross-validation selected C from 0.1, 1 and 10 by average precision. "
        "Out-of-fold training predictions selected each model's F1 threshold. The held-out set "
        "was used only for final evaluation.")])
    region = (315, 541, 568, 649)
    remove(doc[1], region)
    overlay(doc[1], region, [para(
        "<b>Model choice.</b> We used scikit-learn for logistic regression and cross-validation [4]. "
        "Both models used the same split and evaluation procedure. A custom PyTorch training "
        "loop was not needed for this comparison.")])

    region = (315, 88.5, 568, 174)
    remove(doc[2], region)
    overlay(doc[2], region, [para(
        "For the partition-count part of RQ3, we compared one and four Spark partitions. Both "
        "settings processed the same 272,301-row CSV in a local[2] session. Each setting used "
        "matching input and SQL shuffle partition counts. Adaptive query execution was disabled, "
        "and no DataFrames were cached. Each run collected the final weather-surface summary "
        "to complete the computation.")])
    figure(doc[2], (86, 412, 526, 637.8), (45, 389, 567, 637.8), "precision_recall")
    region = (45, 639, 568, 671)
    remove(doc[2], region)
    overlay(doc[2], region, [para(
        "Fig. 2. Precision-recall curves on the common holdout: (a) full range; (b) precision "
        "0-0.10 enlarged. The shaded band in (a) is enlarged in (b). The dotted line marks test "
        "prevalence; AP is average precision.", "caption")])

    # Place the timing figure above the discussion.
    remove(doc[3], (86, 268, 526, 278))
    figure(doc[3], (86, 70, 526, 266.85), (45, 70, 567, 286), "spark_timing")
    region = (45, 289, 568, 311)
    overlay(doc[3], region, [para(
        "Fig. 3. Median elapsed time over three measured runs per configuration. Error bars span "
        "the observed minimum and maximum, not a confidence interval. Labels above the error bars "
        "give the median time in seconds.", "caption")])
    region = (45, 344.5, 298, 418)
    remove(doc[3], region)
    overlay(doc[3], region, [para(
        "Four partitions had the lower median: 4.047 s versus 4.136 s for one partition. The time "
        "ratio was 0.98, a difference of 0.090 s. Extra partitions can increase parallel work but "
        "also add shuffle and scheduling costs. With this small file and only three runs per "
        "setting, the result applies to this local experiment.")])
    region = (315, 332.5, 568, 431)
    remove(doc[3], region)
    overlay(doc[3], region, [para(
        "We used Spark to create one record per collision, summarized fatal shares, and compared "
        "the logistic models on a common test set. For RQ1, clear weather and dry roads had higher "
        "observed fatal shares than snowfall and fresh snow, respectively. These are differences "
        "in severity among the recorded collisions, not estimates of the chance of a crash per journey.")])
    region = (315, 433, 568, 532)
    remove(doc[3], region)
    overlay(doc[3], region, [para(
        "For RQ2, M2 increased AP by 0.0015 on this split. The small gain was not consistent across "
        "the main and sensitivity analyses. At the training-selected thresholds, M2 identified "
        "70 fatal cases versus 37 for M1, with 1,691 false positives versus 909. The Spark experiment "
        "covered the partition-count part of RQ3; input-size, thread-count and cross-framework "
        "comparisons were outside its scope.")])

    # Update code links and reproduction instructions.
    region = (315, 72, 568, 745)
    remove(doc[4], region)
    original = "c89ca66437c6909836c6be883965e6a3e8fbfe70"
    baseline = "d38bb9a30ddf3e0f90f630b20e2a2c41471948e5"
    digest = "d1d4fcc176b387281dadbf02b9e32890174e7e9e07f05961c54e5e7c4487a87c"
    dataset = "https://open.canada.ca/data/en/dataset/1eb9eba7-71d1-4b30-9fb1-30cbdab7e63a/resource/1e2a6aa0-c35f-4736-984a-71f2eac1c1dc"
    dictionary = "https://open.canada.ca/data/en/dataset/1eb9eba7-71d1-4b30-9fb1-30cbdab7e63a/resource/21eb7966-38da-4814-a80e-521bce6c4c27"
    spark = "https://spark.apache.org/docs/3.5.7/"
    logistic = "https://scikit-learn.org/1.8/modules/generated/sklearn.linear_model.LogisticRegression.html"
    ap = "https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.average_precision_score.html"
    content = [
        para("The recorded numerical results originate from " + link(f"{BASE}/commit/{original}", "c89ca66437c6")
             + ". The reproducibility setup and documentation were updated at "
             + link(f"{BASE}/commit/{baseline}", "d38bb9a")
             + ". The figures use the saved result files."),
        para("The " + link(BASE, "GitHub repository") + " contains the analysis code, dependency files, "
             "dataset access instructions and saved summary files. Use its updated dependencies, "
             "including setuptools for Python 3.12."),
        para("After installing dependencies and placing the official CSV in data/, run from the repository root:"),
        Preformatted("python analysis.py \\\n  --input data/2019_dataset_en.csv \\\n  --out verification_results", STYLES["code"]),
        para("A separate run on macOS gave the same collision counts, all 84 grouped cells and the "
             "model metrics. This report uses the original Linux benchmark times. Mac timings "
             "come from a different runtime environment."),
        para("Source CSV SHA-256", "caption"),
        Preformatted(digest[:32] + "\n" + digest[32:], STYLES["code"]),
        para("REFERENCES", "heading"),
        para('[1] Transport Canada, "National Collision Database (2019), English CSV." [Online]. Available:<br/>'
             + link(dataset), "reference"),
        para('[2] Transport Canada, "National Collision Database Data Dictionary." [Online]. Available:<br/>'
             + link(dictionary), "reference"),
        para('[3] Apache Software Foundation, "Apache Spark 3.5.7 documentation." [Online]. Available:<br/>'
             + link(spark), "reference"),
        para('[4] Scikit-learn developers, "LogisticRegression" and "average_precision_score," version 1.8. '
             '[Online]. Available:<br/>' + link(logistic) + "<br/>" + link(ap), "reference"),
    ]
    overlay(doc[4], region, content)

    # Add page numbers and document metadata.
    for i, page in enumerate(doc):
        page.insert_textbox(fitz.Rect(280, 761, 332, 775), str(i+1), fontname="tiro",
                            fontsize=8, align=fitz.TEXT_ALIGN_CENTER)
    doc.set_metadata({"title": "Weather and Road Surface Conditions Associated with Fatal Collision Outcomes in Canada in 2019",
                      "author": "Xiaoshuang Yang and Ruxue Yang",
                      "subject": "CSCI 6686 Big Data Analytics - Deliverable 2"})
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output, garbage=4, deflate=True)
    doc.close()
    print(f"Updated report: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Original five-page report PDF")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "output/pdf/Canadian_Road_Safety_Deliverable_2_IEEE.pdf")
    args = parser.parse_args()
    update(args.source, args.out)
