"""Generate midterm_report.pdf from midterm_report.md using markdown-pdf."""
from markdown_pdf import MarkdownPdf, Section
import os

report_path = os.path.join(os.path.dirname(__file__), "midterm_report.md")
output_path = os.path.join(os.path.dirname(__file__), "midterm_report.pdf")

with open(report_path, "r") as f:
    content = f.read()

pdf = MarkdownPdf(toc_level=2)
pdf.meta["title"] = "SoC 2026 Mid-Term Progress Report"
pdf.meta["author"] = "Shivi"

# Custom CSS for a clean, professional look
css = """
body {
    font-family: 'Georgia', serif;
    font-size: 13px;
    line-height: 1.7;
    color: #1a1a1a;
    max-width: 780px;
    margin: 0 auto;
    padding: 40px 50px;
}
h1 {
    font-size: 26px;
    color: #1e5aa0;
    border-bottom: 2.5px solid #1e5aa0;
    padding-bottom: 8px;
    margin-top: 40px;
}
h2 {
    font-size: 20px;
    color: #333;
    border-bottom: 1px solid #ccc;
    padding-bottom: 4px;
    margin-top: 30px;
}
h3 {
    font-size: 16px;
    color: #444;
    margin-top: 22px;
}
h4 {
    font-size: 14px;
    color: #555;
    margin-top: 16px;
}
code {
    background-color: #f5f5f5;
    padding: 2px 5px;
    border-radius: 3px;
    font-family: 'Courier New', monospace;
    font-size: 12px;
    color: #c7254e;
}
pre {
    background-color: #f8f8f8;
    border: 1px solid #ddd;
    border-radius: 4px;
    padding: 14px 16px;
    overflow-x: auto;
    font-family: 'Courier New', monospace;
    font-size: 11.5px;
    line-height: 1.5;
}
pre code {
    background: none;
    padding: 0;
    color: #333;
}
table {
    width: 100%;
    border-collapse: collapse;
    margin: 16px 0;
    font-size: 12.5px;
}
th {
    background-color: #1e5aa0;
    color: white;
    padding: 9px 12px;
    text-align: left;
}
td {
    padding: 8px 12px;
    border-bottom: 1px solid #e0e0e0;
}
tr:nth-child(even) td {
    background-color: #f7f9fc;
}
blockquote {
    border-left: 4px solid #1e5aa0;
    margin: 16px 0;
    padding: 10px 16px;
    background-color: #f0f4fb;
    color: #333;
    font-style: italic;
}
ul, ol {
    padding-left: 24px;
    margin: 8px 0;
}
li {
    margin: 4px 0;
}
strong {
    color: #1a1a1a;
    font-weight: 700;
}
hr {
    border: none;
    border-top: 1px solid #ddd;
    margin: 30px 0;
}
"""

pdf.add_section(Section(content, toc=True), user_css=css)
pdf.save(output_path)
print(f"PDF saved to: {output_path}")
