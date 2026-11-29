"""Builds LSTM_FINAL_guide.pdf: how the final LSTM works and how to use the
scripts, with flow charts, the validation results and the main figures.

Reads results/validation_metrics.json and figures/*.png, so run it after
validate_lstm.py, predict_lstm.py and plot_lstm.py (or after unzipping the
Colab outputs).

Run (from anywhere):  python LSTM_FINAL/make_guide.py
"""

import json

import pandas as pd
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

from final_setup import FIG_DIR, HERE, RESULTS_DIR, SEEDS, load_best_config

OUT = HERE / "LSTM_FINAL_guide.pdf"

INK, INK_2, MUTED = colors.HexColor("#0b0b0b"), colors.HexColor("#52514e"), colors.HexColor("#898781")
BLUE, BLUE_DARK = colors.HexColor("#2a78d6"), colors.HexColor("#184f95")
BLUE_FILL = colors.HexColor("#eaf2fc")
ORANGE, ORANGE_FILL = colors.HexColor("#eb6834"), colors.HexColor("#fdefe8")
AQUA, AQUA_FILL = colors.HexColor("#1baf7a"), colors.HexColor("#e6f6f0")
GRAY_FILL, GRID = colors.HexColor("#f3f2ee"), colors.HexColor("#c3c2b7")

STYLES = {"file": (ORANGE, ORANGE_FILL), "step": (BLUE, BLUE_FILL),
          "data": (MUTED, GRAY_FILL), "result": (AQUA, AQUA_FILL)}


# ---------------------------------------------------------------- flow-chart helpers
def box(d, x, y, w, h, title, lines=(), kind="step", title_size=8.5, size=7.2):
    """Rounded box with a bold title and centred lines; (x, y) is bottom-left."""
    stroke, fill = STYLES[kind]
    d.add(Rect(x, y, w, h, rx=5, ry=5, fillColor=fill, strokeColor=stroke, strokeWidth=1.1))
    n = 1 + len(lines)
    lead = size + 2.4
    top = y + h / 2 + (n - 1) * lead / 2 - title_size * 0.35
    d.add(String(x + w / 2, top, title, fontName="Helvetica-Bold", fontSize=title_size,
                 fillColor=INK, textAnchor="middle"))
    for i, text in enumerate(lines, start=1):
        d.add(String(x + w / 2, top - i * lead, text, fontName="Helvetica", fontSize=size,
                     fillColor=INK_2, textAnchor="middle"))


def arrow(d, x1, y1, x2, y2, color=INK_2, label=None):
    d.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=1.1))
    import math
    ang = math.atan2(y2 - y1, x2 - x1)
    s = 5
    p1 = (x2 - s * math.cos(ang - 0.45), y2 - s * math.sin(ang - 0.45))
    p2 = (x2 - s * math.cos(ang + 0.45), y2 - s * math.sin(ang + 0.45))
    d.add(Polygon([x2, y2, *p1, *p2], fillColor=color, strokeColor=color, strokeWidth=0.5))
    if label:
        d.add(String((x1 + x2) / 2 + 4, (y1 + y2) / 2, label, fontName="Helvetica-Oblique",
                     fontSize=6.8, fillColor=MUTED))


def bracket(d, x, y_bottom, y_top, label, sub=None, color=ORANGE):
    d.add(Line(x, y_bottom, x, y_top, strokeColor=color, strokeWidth=1.4))
    d.add(Line(x - 5, y_bottom, x, y_bottom, strokeColor=color, strokeWidth=1.4))
    d.add(Line(x - 5, y_top, x, y_top, strokeColor=color, strokeWidth=1.4))
    mid = (y_bottom + y_top) / 2
    d.add(String(x + 7, mid + 2, label, fontName="Helvetica-Bold", fontSize=8, fillColor=INK))
    if sub:
        d.add(String(x + 7, mid - 8, sub, fontName="Helvetica", fontSize=7, fillColor=INK_2))


def legend(d, x, y, items):
    for kind, text in items:
        stroke, fill = STYLES[kind]
        d.add(Rect(x, y, 10, 8, rx=2, ry=2, fillColor=fill, strokeColor=stroke, strokeWidth=1))
        d.add(String(x + 14, y + 1, text, fontName="Helvetica", fontSize=7, fillColor=INK_2))
        x += 20 + 4.3 * len(text)


# ---------------------------------------------------------------- chart A: the model
def chart_model(cfg):
    W, H = 500, 375
    d = Drawing(W, H)
    x, w, h, gap = 20, 330, 38, 9
    steps = [
        ("data", "Raw flight records", ["260 training engines run to retirement, 100 test engines cut off earlier",
                                        "3 operating settings, 21 sensors, regime label (6 regimes)"]),
        ("step", "Regime normalization", ["each sensor z-scored within its regime against a healthy baseline",
                                          "(fleet's first 30 flights), so wear is no longer hidden by the regime"]),
        ("step", "Sensor selection", ["Fisher score >= 2 between healthy and degraded flights, speeds excluded:",
                                      "Ps30, T50, BPR, htBleed, T24, T30"]),
        ("step", "PCA health indicator", ["PC1 of the six normalized sensors (71% of variance), higher = more worn;",
                                          "health (15-flight mean), health_delta, health_slope"]),
        ("step", "Feature vector per flight", ["6 sensors + 3 health features + flight number = 10 inputs,",
                                               "standardized with training-engine statistics"]),
        ("step", f"Window of the last {cfg['window']} flights", ["ends at the flight being predicted; early flights padded",
                                                                  "by repeating the first one, so every flight gets a prediction"]),
        ("result", f"LSTM: {cfg['layers']} layers x {cfg['hidden']} units -> dropout -> linear",
         [f"output x 125 = RUL in flights (target capped at 125); trained with MSE, Adam, lr {cfg['lr']:.1e}",
          "5 seeds trained; the reported prediction is their mean"]),
    ]
    ys = []
    for i, (kind, title, lines) in enumerate(steps):
        y = H - 30 - (i + 1) * h - i * gap
        ys.append(y)
        box(d, x, y, w, h, title, lines, kind)
        if i:
            arrow(d, x + w / 2, ys[i - 1], x + w / 2, y + h)
    bracket(d, x + w + 14, ys[4], ys[0] + h, "features.ipynb", "writes Features/*.csv")
    bracket(d, x + w + 14, ys[6], ys[5] + h, "lstm.py", "windows, model, training")
    legend(d, x, H - 14, [("data", "data"), ("step", "processing step"), ("result", "model")])
    return d


# ---------------------------------------------------------------- chart B: validation protocol
def chart_protocol(cfg, m):
    W, H = 500, 400
    d = Drawing(W, H)
    # row 1
    box(d, 150, 350, 200, 38, "260 training engines", ["full histories, true RUL known"], "data")
    # row 2
    box(d, 20, 280, 190, 40, "208 train engines", ["the model learns from these"], "data")
    box(d, 290, 280, 190, 40, "52 validation engines", ["split by engine, never trained on"], "data")
    arrow(d, 220, 350, 115, 320)
    arrow(d, 280, 350, 385, 320)
    # row 3
    box(d, 255, 215, 105, 40, "26 tune", ["chose all settings"], "data")
    box(d, 375, 215, 105, 40, "26 holdout", ["used for nothing", "until the end"], "data")
    arrow(d, 360, 280, 307, 255)
    arrow(d, 410, 280, 427, 255)
    # row 4: search
    box(d, 20, 150, 340, 44, "Bayesian search (Optuna, 50 trials on Colab)",
        [f"trains on 208, scores each trial on tune: window {cfg['window']}, {cfg['layers']} x {cfg['hidden']} units,",
         f"dropout {cfg['dropout']:.2f}, lr {cfg['lr']:.1e}, batch {cfg['batch']}, best at epoch {cfg['epochs']}"], "step")
    arrow(d, 115, 280, 115, 194)
    arrow(d, 300, 215, 260, 194)
    # row 5: final training
    box(d, 20, 85, 340, 44, f"Final training: {len(SEEDS)} seeds on the 208 engines",
        [f"weights kept at epoch {cfg['epochs']} (fixed by the search, not by the holdout);",
         "validate_lstm.py also scores every epoch, for the RMSE curves"], "step")
    arrow(d, 190, 150, 190, 129)
    # row 6: holdout score
    lines = ([f"RMSE {m['rmse']:.2f}", f"MAE {m['mae']:.2f}", f"bias {m['bias']:+.2f}",
              "(mean of seeds)"] if m else ["scored once,", "after the final", "training"])
    box(d, 375, 85, 105, 64, "Holdout score", lines, "result")
    arrow(d, 427, 215, 427, 149)
    arrow(d, 360, 107, 375, 107)
    # row 7: test
    box(d, 20, 15, 460, 44, "Test predictions (predict_lstm.py)",
        ["100 test engines, RUL at the last observed flight = mean of the 5 seed models;",
         "their min-max spread shows how much the seeds disagree. True test RULs are not used."], "result")
    arrow(d, 190, 85, 190, 59)
    return d


# ---------------------------------------------------------------- chart C: using the scripts
def chart_usage():
    W, H = 500, 385
    d = Drawing(W, H)
    rows = [
        ("features.ipynb", ["run once; builds the feature tables"], "Features/", ["features_{train,val,test}.csv"]),
        ("tune_lstm_colab.ipynb", ["optional, Colab GPU: redo the search"], "colab_results/", ["optuna_lstm.db (50 trials)"]),
        ("validate_lstm.py", ["5 seeds x 30 epochs, ~30 min CPU"], "models/  results/",
         ["lstm_seed0-4.pt, training_history.csv", "holdout_predictions.csv", "validation_metrics.json"]),
        ("predict_lstm.py", ["seconds; uses the 5 saved models"], "results/", ["test_predictions.csv", "test_trajectories.csv"]),
        ("plot_lstm.py", ["seconds"], "figures/", ["01-08 *.png"]),
        ("make_guide.py", ["seconds"], "LSTM_FINAL_guide.pdf", ["this document"]),
    ]
    x1, w1, x2, w2, h, gap = 20, 165, 228, 165, 46, 12
    ys = []
    for i, (script, sub, out, out_lines) in enumerate(rows):
        y = H - 25 - (i + 1) * h - i * gap
        ys.append(y)
        box(d, x1, y, w1, h, script, sub, "file")
        box(d, x2, y, w2, h, out, out_lines, "data")
        arrow(d, x1 + w1, y + h / 2, x2, y + h / 2)
        d.add(String((x1 + w1 + x2) / 2, y + h / 2 + 4, "writes", fontName="Helvetica-Oblique",
                     fontSize=6.8, fillColor=MUTED, textAnchor="middle"))
        if i:
            arrow(d, x1 + w1 / 2, ys[i - 1], x1 + w1 / 2, y + h)
    xb, mid = x2 + w2 + 12, (ys[5] + ys[2] + h) / 2
    bracket(d, xb, ys[5], ys[2] + h, "Colab GPU", None, color=BLUE)
    for k, text in enumerate(["validate_lstm_colab.ipynb", "runs these four", "and zips the outputs"]):
        d.add(String(xb + 7, mid - 10 - 9 * k, text, fontName="Helvetica", fontSize=7,
                     fillColor=INK_2))
    legend(d, x1, H - 14, [("file", "script / notebook"), ("data", "what it writes")])
    return d


# ---------------------------------------------------------------- document
def table(rows, widths, header=True):
    # body cells become Paragraphs so long text wraps inside its column
    cell = ParagraphStyle("cell", fontName="Helvetica", fontSize=8.5, leading=10.5, textColor=INK)
    first = 1 if header else 0
    rows = rows[:first] + [[Paragraph(c, cell) if isinstance(c, str) else c for c in r]
                           for r in rows[first:]]
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    style = [("FONT", (0, 0), (-1, -1), "Helvetica", 8.5),
             ("TEXTCOLOR", (0, 0), (-1, -1), INK),
             ("LINEBELOW", (0, 0), (-1, -1), 0.4, GRID),
             ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style += [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5),
                  ("LINEBELOW", (0, 0), (-1, 0), 0.9, INK_2)]
    t.setStyle(TableStyle(style))
    return t


def figure(name, caption, width=6.6 * inch):
    path = FIG_DIR / name
    img = Image(str(path))
    img.drawHeight = width * img.imageHeight / img.imageWidth
    img.drawWidth = width
    return KeepTogether([img, Paragraph(caption, CAPTION), Spacer(1, 10)])


base = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=15,
                    textColor=INK, spaceBefore=4, spaceAfter=6)
H2 = ParagraphStyle("h2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=11.5,
                    textColor=INK, spaceBefore=10, spaceAfter=4)
BODY = ParagraphStyle("body", parent=base["BodyText"], fontName="Helvetica", fontSize=9.2,
                      leading=12.5, textColor=INK, alignment=TA_LEFT, spaceAfter=5)
CAPTION = ParagraphStyle("cap", parent=BODY, fontSize=8, leading=10.5, textColor=INK_2)
CODE = ParagraphStyle("code", parent=BODY, fontName="Courier", fontSize=8.3, leading=11,
                      backColor=colors.HexColor("#f3f2ee"), borderPadding=5, spaceBefore=4,
                      spaceAfter=8)


def results_summary(summary, test):
    ens = summary["metrics"]["ensemble"]["all_windows"]
    last = summary["metrics"]["ensemble"]["last_flight"]
    return [
        table([["", "Holdout engines (26)"],
               ["RMSE, every flight (mean of 5 seeds)", f"{ens['rmse']:.2f} flights"],
               ["RMSE, single seeds", f"{summary['single_seed_rmse_mean']:.2f} ± "
                                      f"{summary['single_seed_rmse_std']:.2f}"],
               ["MAE / bias (predicted - true)", f"{ens['mae']:.2f} / {ens['bias']:+.2f}"],
               ["RMSE at the last flight (true RUL 0)", f"{last['rmse']:.2f}"],
               ["Test engines predicted", f"{len(test)} (true RULs not used)"]],
              [3.2 * inch, 2.2 * inch]),
        Spacer(1, 6),
        Paragraph("The holdout engines were not used to choose anything: not the settings, not the "
                  "epoch, not the features. Their RMSE is the fair estimate of how far off a prediction "
                  "is, in flights, at any point in an engine's life.", BODY),
    ]


NO_RESULTS = ("<b>No results yet.</b> This copy was built before the validation ran. Run "
              "<font face='Courier'>validate_lstm_colab.ipynb</font> on a Colab GPU (section 3): it "
              "rebuilds this guide with the holdout scores and the figures.")


def results_figures(cfg):
    return [
        figure("01_rmse_per_epoch.png",
               "RMSE after each epoch on the three engine groups. A training curve that keeps falling "
               "while the tune and holdout curves level off or rise means the extra epochs only fit "
               f"the training engines. Weights are kept at epoch {cfg['epochs']}, the epoch the search "
               "chose; the later epochs are shown, not used."),
        figure("02_holdout_rmse_by_seed.png",
               "Holdout RMSE of each seed and of their mean. The spread between seeds is the "
               "run-to-run noise; averaging the seeds usually removes part of it."),
        figure("03_holdout_predicted_vs_true.png",
               "Every holdout flight. Points on the dashed line are perfect; the column at 125 is early "
               "life, where the target is capped.", width=4.6 * inch),
        figure("04_holdout_engines.png",
               "Six holdout engines from shortest to longest life. The flat part of the true RUL is "
               "the 125-flight cap; after it, a good prediction follows the straight countdown to 0."),
        figure("05_holdout_error_by_rul.png",
               "Error by true remaining life. Above zero means the model predicts more life than "
               "remains, the costly direction for maintenance."),
        figure("06_test_predictions.png",
               "Test engines: predicted RUL at the last observed flight, with the spread of the five "
               "seeds."),
        figure("07_test_trajectories.png",
               "Predicted RUL at every observed flight of every test engine. Lines that fall steadily "
               "mean the predictions stay consistent as each engine ages."),
        figure("08_test_health_vs_predicted.png",
               "Left: each test engine's health indicator placed by its predicted RUL, against the "
               "training fleet's median. Right: health indicator at the last observed flight against "
               "predicted RUL; a strong negative correlation means more wear, less predicted life."),
    ]


def main():
    have_results = all(p.exists() for p in [RESULTS_DIR / "validation_metrics.json",
                                             RESULTS_DIR / "test_predictions.csv",
                                             FIG_DIR / "01_rmse_per_epoch.png"])
    if have_results:
        summary = json.loads((RESULTS_DIR / "validation_metrics.json").read_text())
        cfg, ens = summary["config"], summary["metrics"]["ensemble"]["all_windows"]
        test = pd.read_csv(RESULTS_DIR / "test_predictions.csv")
    else:
        cfg, _ = load_best_config()
        ens = None

    story = [
        Paragraph("Final LSTM for engine RUL prediction", H1),
        Paragraph("How the model works, how it was validated, and how to run the scripts in "
                  "<font face='Courier'>LSTM_FINAL/</font>.", BODY),
        Spacer(1, 4),
        *(results_summary(summary, test) if have_results else [Paragraph(NO_RESULTS, BODY)]),
        Paragraph("1. How the model works", H2),
        Paragraph("Each prediction starts from the flights recorded so far. The feature steps turn "
                  "21 noisy sensors into a clean wear signal; the LSTM reads that signal over the last "
                  f"{cfg['window']} flights and outputs the remaining useful life.", BODY),
        chart_model(cfg),
        PageBreak(),
        Paragraph("2. How it was trained and validated", H2),
        Paragraph("The 260 training engines are split by engine, so no engine is on both sides. "
                  "The search and the final training only ever see the 208 train engines and the 26 "
                  "tune engines; the 26 holdout engines are scored once, at the end.", BODY),
        chart_protocol(cfg, ens),
        PageBreak(),
        Paragraph("3. How to use the scripts", H2),
        Paragraph("Run the scripts in this order. Each reads what the step before it wrote, so "
                  "after a change you only rerun from that step on.", BODY),
        chart_usage(),
        Paragraph("On a Colab GPU (recommended)", H2),
        Paragraph("Validation is the only slow step. <font face='Courier'>validate_lstm_colab.ipynb"
                  "</font> runs the four scripts on a Colab GPU, unchanged:", BODY),
        Paragraph("1. Commit and push <font face='Courier'>LSTM_FINAL/</font> to a GitHub branch; set "
                  "<font face='Courier'>BRANCH</font> in the notebook to it.<br/>"
                  "2. In Colab (browser or VS Code's Colab extension): Runtime &gt; Change runtime "
                  "type &gt; GPU, then Run all.<br/>"
                  "3. It prints the results into the notebook and downloads "
                  "<font face='Courier'>lstm_final_results.zip</font> (models, results, figures and "
                  "this PDF). Unzip it into <font face='Courier'>LSTM_FINAL/</font>.", BODY),
        Paragraph("Locally", H2),
        Paragraph("From the repository root (validation takes about 30 minutes on a CPU):", BODY),
        Paragraph("python LSTM_FINAL/validate_lstm.py<br/>python LSTM_FINAL/predict_lstm.py<br/>"
                  "python LSTM_FINAL/plot_lstm.py<br/>python LSTM_FINAL/make_guide.py", CODE),
        KeepTogether([Paragraph("Which to use when", H2),
        table([["Situation", "Use"],
               ["Run the validation", "validate_lstm_colab.ipynb on a Colab GPU; unzip its "
                                      "download into LSTM_FINAL/"],
               ["Only new test predictions or figures", "predict_lstm.py, plot_lstm.py, "
                                                        "make_guide.py locally (seconds each)"],
               ["Search the settings again", "tune_lstm_colab.ipynb; put its optuna_lstm.db in "
                                             "colab_results/, then rerun the validation"]],
              [2.4 * inch, 4.2 * inch])]),
        Paragraph("4. Output files", H2),
        table([["File", "Contents"],
               ["models/lstm_seed{0-4}.pt", f"weights of each seed at epoch {cfg['epochs']}"],
               ["results/training_history.csv", "train / tune / holdout RMSE per seed and epoch"],
               ["results/holdout_predictions.csv", "every holdout flight: true RUL, each seed, mean, spread"],
               ["results/validation_metrics.json", "settings, and RMSE / MAE / bias per seed and for the mean"],
               ["results/test_predictions.csv", "per test engine: flights observed, predicted RUL, "
                                                "seed spread"],
               ["results/test_trajectories.csv", "predicted RUL at every observed test flight"],
               ["figures/*.png", "the figures on the following pages"]],
              [2.4 * inch, 4.2 * inch]),
        Paragraph("5. Results", H2),
        *(results_figures(cfg) if have_results else [Paragraph(NO_RESULTS, BODY)]),
        Paragraph("Notes", H2),
        Paragraph("• Results differ slightly between a CPU and a GPU run, and between machines, "
                  "because training is random; the five seeds show how large that variation is.", BODY),
        Paragraph("• The test engines' true RULs (GroundTruth/) are not used anywhere, so the test "
                  "set stays a fair final check.", BODY),
        Paragraph("• Early in life the target is capped at 125 flights: the sensors show no wear yet, "
                  "so the model is not asked to tell 200 flights from 300.", BODY),
    ]

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(0.75 * inch, 0.5 * inch, "LSTM_FINAL guide")
        canvas.drawRightString(letter[0] - 0.75 * inch, 0.5 * inch, f"page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.75 * inch,
                            rightMargin=0.75 * inch, topMargin=0.7 * inch, bottomMargin=0.8 * inch,
                            title="Final LSTM for engine RUL prediction")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
