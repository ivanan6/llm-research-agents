import os
import textwrap

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import cm
from datetime import datetime


def write_pdf_simple(pdf_path: str, title: str, text: str):
    os.makedirs(os.path.dirname(pdf_path) or ".", exist_ok=True)

    c = canvas.Canvas(pdf_path, pagesize=A4)
    width, height = A4
    x = 2 * cm
    y = height - 2 * cm
    max_chars = 85

    c.setFont("Helvetica-Bold", 14)
    c.drawString(x, y, title)
    y -= 1.2 * cm

    c.setFont("Helvetica", 10)
    for line in text.splitlines():

        if len(line) > max_chars:
            wrapped_lines = textwrap.wrap(line, width=max_chars)
        else:
            wrapped_lines = [line]

        for wrapped_line in wrapped_lines:

            if y < 2 * cm:
                c.showPage()
                y = height - 2 * cm
                c.setFont("Helvetica", 10)

            c.drawString(x, y, wrapped_line)
            y -= 0.5 * cm

    c.save()
    return pdf_path


def export_result_to_pdf(result: dict) -> str:

    final_output = result.get('final_output', {})

    lines = []

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines.append(f"Generated: {timestamp}")
    lines.append(f"Iterations: {result.get('iterations', 0)}")
    lines.append("")

    lines.append("-" * 70)
    lines.append("SUMMARY")
    lines.append("-" * 70)
    summary = final_output.get('summary', 'No summary available')
    lines.append(summary)
    lines.append("")

    papers = final_output.get('papers', [])
    if papers:
        lines.append("-" * 70)
        lines.append("RESEARCH PAPERS")
        lines.append("-" * 70)

        for i, paper in enumerate(papers, 1):
            title = paper.get('title', 'Untitled')
            link = paper.get('link', '') or paper.get('pdf_url', '')
            content = paper.get('short_content', '')

            lines.append(f"{i}. {title}")
            if link:
                lines.append(f"   Link: {link}")
            if content:
                lines.append(f"   {content}")
            lines.append("")

    insights = final_output.get('cross_paper_insights', [])
    if insights:
        lines.append("-" * 70)
        lines.append("KEY INSIGHTS")
        lines.append("-" * 70)
        for insight in insights:
            lines.append(f"- {insight}")
        lines.append("")

    confidence = final_output.get('confidence', 'unknown')
    lines.append(f"Confidence: {confidence}")

    timestamp_file = datetime.now().strftime("%Y%m%d_%H%M%S")
    pdf_path = f"research_report_{timestamp_file}.pdf"

    text_content = "\n".join(lines)
    return write_pdf_simple(
        pdf_path=pdf_path,
        title="Research Report",
        text=text_content
    )