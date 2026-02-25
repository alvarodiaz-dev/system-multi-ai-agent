from langchain.tools import tool
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_openai.chat_models import ChatOpenAI
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
import smtplib
import os
from email.message import EmailMessage
from langchain.tools import tool
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    PageBreak
)
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
import re
from datetime import datetime

llm = ChatOpenAI(
    model="meta-llama/llama-3.1-8b-instruct",
    temperature=0,
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
)

def clean_markdown(text: str) -> str:
    """Convierte markdown básico a formato compatible con ReportLab"""

    text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text)

    text = re.sub(r"^### (.*)", r"<b>\1</b>", text, flags=re.MULTILINE)
    text = re.sub(r"^## (.*)", r"<b>\1</b>", text, flags=re.MULTILINE)
    text = re.sub(r"^# (.*)", r"<b>\1</b>", text, flags=re.MULTILINE)

    return text

@tool
def search_web_serper(query: str) -> str:
    """
    Busca información actualizada en tiempo real en la web sobre uno o varios tópicos especifico
    """
    search = GoogleSerperAPIWrapper()
    return search.run(query)

@tool
def generate_report(topic: str, web_content: str) -> str:
    """
    Genera un reporte estructurado, extenso y lo mas detallado posible con referencias basado en información web
    """

    prompt = f"""
    Crea un reporte profesional, super detallado y extenso sobre: {topic}

    Usa esta información actualizada:
    {web_content}

    El reporte debe incluir:
    - Título
    - Resumen ejecutivo
    - Desarrollo
    - Conclusiones
    - Referencias (con URLs)
    """

    reponse = llm.invoke(prompt)

    return reponse.content

@tool
def generate_pdf(report_text: str, filename: str) -> str:
    """
    Genera un PDF profesional con diseño mejorado
    """

    doc = SimpleDocTemplate(
        filename,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=60,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        'TitleStyle',
        parent=styles['Heading1'],
        fontSize=22,
        spaceAfter=20,
        textColor=colors.HexColor("#1F2937"),
    )

    heading_style = ParagraphStyle(
        'HeadingStyle',
        parent=styles['Heading2'],
        fontSize=16,
        spaceBefore=12,
        spaceAfter=8,
        textColor=colors.HexColor("#111827"),
    )

    body_style = ParagraphStyle(
        'BodyStyle',
        parent=styles['Normal'],
        fontSize=11,
        leading=16,
        spaceAfter=8,
    )

    elements = []

    report_text = clean_markdown(report_text)

    lines = report_text.split("\n")

    elements.append(Paragraph("REPORTE PROFESIONAL", title_style))
    elements.append(Spacer(1, 0.3 * inch))
    elements.append(Paragraph(f"Generado el: {datetime.now().strftime('%d/%m/%Y')}", body_style))
    elements.append(PageBreak())

    for line in lines:

        line = line.strip()

        if not line:
            elements.append(Spacer(1, 0.2 * inch))
            continue

        if line.lower().startswith("resumen") or \
           line.lower().startswith("desarrollo") or \
           line.lower().startswith("conclusiones") or \
           line.lower().startswith("referencias"):

            elements.append(Spacer(1, 0.3 * inch))
            elements.append(Paragraph(f"<b>{line}</b>", heading_style))
            elements.append(Spacer(1, 0.2 * inch))

        else:
            elements.append(Paragraph(line, body_style))

    doc.build(elements)

    return filename

@tool
def send_email(recipient: str, file_path: str) -> str:
    """
    Envía el PDF generado por correo.
    """

    EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD")

    msg = EmailMessage()
    msg["Subject"] = "Reporte solicitado"
    msg["From"] = "alvarocesardiazchang2@gmail.com"
    msg["To"] = recipient
    msg.set_content("Se adjunta el reporte del topico solicitado")

    with open(file_path, "rb") as f:
        msg.add_attachment(
            f.read(),
            maintype="application",
            subtype="pdf",
            filename=file_path
        )
    
    with smtplib.SMTP("smtp.gmail.com", 587) as server:
        server.starttls()
        server.login("alvarocesardiazchang2@gmail.com", EMAIL_PASSWORD)
        server.send_message(msg)

    return "Email enviado correctamente"

