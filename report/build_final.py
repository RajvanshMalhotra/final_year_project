"""
Build a preview PDF of report.tex without a LaTeX installation:
LaTeX -> (citations numbered here) -> pandoc HTML -> headless Chrome PDF.
For the final version, compile report.tex in Overleaf (or any LaTeX) with the figures/ folder.
"""
import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

tex = open(os.path.join(HERE, "report_final.tex")).read()
keys = re.findall(r"\\bibitem\{([^}]+)\}", tex)
num = {k: i + 1 for i, k in enumerate(keys)}
tex = re.sub(r"\\cite\{([^}]+)\}",
             lambda m: "[" + ", ".join(str(num[k.strip()]) for k in m.group(1).split(",")) + "]", tex)
bib = tex[tex.index(r"\begin{thebibliography}"):tex.index(r"\end{thebibliography}") + len(r"\end{thebibliography}")]
items = re.split(r"\\bibitem\{[^}]+\}", bib.split("\n", 1)[1].rsplit(r"\end{thebibliography}", 1)[0])[1:]
refs = "\\chapter*{References}\n\\begin{enumerate}\n" + "".join(f"\\item {t.strip()}\n" for t in items) + "\\end{enumerate}\n"
tex = tex.replace(bib, refs)
tex = tex.replace(r"\tableofcontents", "").replace(r"\listoffigures", "").replace(r"\listoftables", "")
tmp = os.path.join(HERE, "_final_preview.tex")
open(tmp, "w").write(tex)
html = os.path.join(HERE, "report_final.html")
subprocess.run(["pandoc", tmp, "-f", "latex", "-t", "html5", "-s", "--mathml", "--toc", "--toc-depth=2",
                "--number-sections", "-c", "style.css", "--metadata", "title=Autonomous GPU Cluster Optimization",
                "-o", html], check=True, cwd=HERE)
os.remove(tmp)
page = open(html).read()
toc = re.search(r'<nav id="TOC".*?</nav>', page, re.S).group(0)
page = page.replace(toc, "")
page = page.replace('<h1 data-number="1"', '<section class="toc"><h1 class="unnumbered">Contents</h1>' + toc + '</section>\n<h1 data-number="1"', 1)
open(html, "w").write(page)
subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--user-data-dir=" + os.path.join(os.environ.get("TMPDIR", "/tmp"), "report-final-chrome"),
                "--no-pdf-header-footer", f"--print-to-pdf={HERE}/Autonomous_GPU_Cluster_Optimization_End_Sem_Report_CO-45.pdf", "file://" + html],
               timeout=120, capture_output=True)
print("wrote", os.path.join(HERE, "Autonomous_GPU_Cluster_Optimization_End_Sem_Report_CO-45.pdf"))
