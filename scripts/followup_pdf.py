"""Renders docs/REVIEW3_FOLLOWUP.md (+ key figures) to reports/PW26_DN_03_Review3_Followup.pdf with headless Edge."""
import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "docs" / "REVIEW3_FOLLOWUP.md"
HTML = ROOT / "reports" / "PW26_DN_03_Review3_Followup.html"
PDF = ROOT / "reports" / "PW26_DN_03_Review3_Followup.pdf"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
FIG = (ROOT / "results" / "figures").as_uri()

FIGURES = {  # inserted after the section whose heading starts with the key
    "## 2.": ["14_model_comparison_vs_baseline.png", "16_holdout_final_vs_baseline.png", "15_class_weight_sweep.png"],
    "## 4.": ["12_leakage_shuffled_labels.png", "13_leakage_ladder.png", "11_leakage_labels.png"],
    "## 5.": ["17_all_rows_vs_recorded.png", "18_unknown_rows_scores.png"],
}

text = MD.read_text(encoding="utf-8")
parts, current = [], []
for line in text.splitlines():
    if line.startswith("## ") and current:
        parts.append("\n".join(current)); current = []
    current.append(line)
parts.append("\n".join(current))
out = []
for p in parts:
    out.append(p)
    for key, figs in FIGURES.items():
        if p.startswith(key):
            out += [f'\n<p class="fig"><img src="{FIG}/{f}"></p>\n' for f in figs]
body = markdown.markdown("\n\n".join(out), extensions=["tables", "fenced_code"])

css = """
@page { size: A4; margin: 16mm 14mm; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 9.6pt; line-height: 1.42; color: #1b1b1b;
       font-variant-ligatures: none; }
h1 { font-size: 17pt; margin: 0 0 4px; color: #12355b; }
h2 { font-size: 12.5pt; color: #12355b; border-bottom: 1.5px solid #12355b; padding-bottom: 2px; margin-top: 18px;
     break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 8px 0 10px; font-size: 8.4pt; break-inside: avoid; }
th, td { border: 1px solid #bfc7d1; padding: 3px 5px; vertical-align: top; }
th { background: #e8eef5; text-align: left; }
code { font-family: Consolas, monospace; font-size: 8.6pt; background: #f2f4f7; padding: 0 2px; }
pre { background: #f2f4f7; padding: 6px 8px; font-size: 8.4pt; }
p.fig { text-align: center; break-inside: avoid; margin: 6px 0; }
p.fig img { max-width: 100%; max-height: 92mm; }
ul { padding-left: 16px; } li { margin: 2px 0; }
"""
HTML.parent.mkdir(exist_ok=True)
HTML.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>PW26_DN_03 Review-3 follow-up</title>"
                f"<style>{css}</style></head><body>{body}</body></html>", encoding="utf-8")
subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                f"--print-to-pdf={PDF}", HTML.as_uri()], check=True, timeout=120)
print("wrote", PDF)
