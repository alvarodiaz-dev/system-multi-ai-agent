from langchain.tools import tool
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_openai.chat_models import ChatOpenAI
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
import smtplib
import os
from email.message import EmailMessage

llm = ChatOpenAI(
    model="meta-llama/llama-3.1-8b-instruct",
    temperature=0,
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
)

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
    Genera un reporte estructurado con referencias basado en información web
    """

    prompt = f"""
    Crea un reporte profesional sobre: {topic}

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
    Genera un PDF profesional del reporte
    """

    doc = SimpleDocTemplate(filename)
    styles = getSampleStyleSheet()
    elements = []

    for line in report_text.split("\n"):
        elements.append(Paragraph(line, styles["Normal"]))
        elements.append(Spacer(1,12))
    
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

