"""report.md -> report.pdf (A4) via python-markdown + a headless Chromium browser (Edge or Chrome).

  pip install markdown
  python src/build_report_pdf.py
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSS = """
@page { size: A4; margin: 15mm 16mm 15mm 16mm; }
body { font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; font-size: 9.6pt; line-height: 1.38;
       color: #1a1a1a; }
h1 { font-size: 16pt; margin: 0 0 4pt; color: #0b3d6b; }
h2 { font-size: 12pt; margin: 12pt 0 4pt; color: #0b3d6b; border-bottom: 1.2px solid #0b3d6b; padding-bottom: 2pt; }
h3 { font-size: 10.5pt; margin: 9pt 0 3pt; color: #1f4e79; }
p { margin: 3pt 0 5pt; text-align: justify; }
ul, ol { margin: 2pt 0 5pt; padding-left: 16pt; } li { margin: 1.5pt 0; }
table { border-collapse: collapse; margin: 5pt auto 7pt; font-size: 8.4pt; page-break-inside: avoid; }
th, td { border: 0.6px solid #9aa7b4; padding: 2.2pt 5pt; }
th { background: #e8eef5; }
tr:nth-child(even) td { background: #f7f9fb; }
code { font-family: Consolas, "Courier New", monospace; font-size: 8.4pt; background: #f1f3f5; padding: 0 2pt;
       border-radius: 2px; }
hr { border: 0; border-top: 0.8px solid #c9d1d9; margin: 8pt 0; }
figure { margin: 6pt 0 8pt; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-size: 8.3pt; color: #444; margin-top: 2pt; }
.w55 img { width: 55%; } .w80 img { width: 80%; }
"""
WIDTHS = {"fig2_": "w55", "fig3_": "w80"}


def to_figures(html):
    def repl(m):
        src, alt = m.group(1), m.group(2)
        cls = next((c for k, c in WIDTHS.items() if k in src), "")
        return f'<figure class="{cls}"><img src="{src}" alt=""><figcaption>{alt}</figcaption></figure>'
    html = re.sub(r'<p><img alt="([^"]*)" src="([^"]*)" ?/?></p>', lambda m: repl(type("M", (), {
        "group": lambda self, i: (m.group(2) if i == 1 else m.group(1))})()), html)
    return html


def find_browser():
    for p in [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              shutil.which("chromium"), shutil.which("google-chrome"), shutil.which("msedge")]:
        if p and os.path.exists(p):
            return p
    sys.exit("No Chromium-based browser found")


def main():
    md = open(os.path.join(ROOT, "report.md"), encoding="utf-8").read()
    body = to_figures(markdown.markdown(md, extensions=["tables", "sane_lists"]))
    html_path = os.path.join(ROOT, "report.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(f'<!doctype html><html><head><meta charset="utf-8"><title>Reproducibility Report — G1</title>'
                f'<style>{CSS}</style></head><body>{body}</body></html>')
    pdf = os.path.join(ROOT, "report.pdf")
    if os.path.exists(pdf):
        os.remove(pdf)
    # a separate profile forces a fresh browser process (otherwise a running Edge/Chrome swallows the job)
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run([find_browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={profile}", f"--print-to-pdf={pdf}",
                        "file:///" + html_path.replace("\\", "/")],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
        for _ in range(60):
            if os.path.exists(pdf) and os.path.getsize(pdf) > 0:
                break
            time.sleep(1)
    os.remove(html_path)
    if not os.path.exists(pdf):
        sys.exit("PDF was not produced")
    print("wrote", pdf)


if __name__ == "__main__":
    main()
