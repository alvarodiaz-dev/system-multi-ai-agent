from agents.router.router import GlobalState
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END
from agents.pdf_generator_agent.tools.tools import generate_pdf, generate_report, search_web_serper, send_email
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
import json
import os

class PdfParams(BaseModel):
    topic: str = Field(description="Tema PRINCIPAL de 2 a 5 palabras. Ejemplo: 'Primera Guerra Mundial'.")
    email: str = Field(description="Email del destinatario si existe, sino 'N/A'")

def extraction_node(state: GlobalState):
    print("--- 1. NODO EXTRACCIÓN ---")
    
    llm = ChatOpenAI(
        model="meta-llama/llama-3.1-8b-instruct",
        temperature=0,
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1",
    )
    
    last_msg = state["messages"][-1].content
    
    prompt = f"""
    Eres un extractor de datos. Tu tarea es extraer el TEMA y el EMAIL de la solicitud del usuario.
    
    Solicitud: "{last_msg}"
    
    Responde ÚNICAMENTE con un JSON válido con este formato:
    {{
        "topic": "El tema principal aquí (max 5 palabras)",
        "email": "el correo aquí o 'N/A'"
    }}
    
    No añadas texto extra. Solo el JSON.
    """
    
    try:
        response = llm.invoke(prompt)
        content = response.content.strip()
        
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
            
        data = json.loads(content)
        
        topic = data.get("topic", "Reporte General")
        email = data.get("email", "N/A")
        
        if email == "N/A" or "@" not in email:
            email = "alvarocesardiazchang2@gmail.com"
            
        print(f"Datos extraídos: Tema='{topic}', Email='{email}'")
        
        return {
            "topic": topic,
            "email": email
        }
        
    except Exception as e:
        print(f"Fallo extracción ({e}). Usando valores por defecto.")
        return {
            "topic": "Reporte General", 
            "email": "alvarocesardiazchang2@gmail.com"
        }

def search_node(state: GlobalState):
    print(f"--- 2. NODO BÚSQUEDA (Tema: {state.get('topic')}) ---")
    try:
        topic = state.get("topic", "General")
        result = search_web_serper.invoke(topic)
        print("Búsqueda finalizada")
        return {"web_content": result}
    except Exception as e:
        print(f"Error buscando: {e}")
        return {"web_content": "No se encontró información."}

def report_node(state: GlobalState):
    print("--- 3. NODO REPORTE ---")
    try:
        content = state.get("web_content", "")
        if not content: content = "No hay info web."
            
        result = generate_report.invoke({
            "topic": state["topic"],
            "web_content": content[:10000]
        })
        print("Reporte generado")
        return {"report_text": result}
    except Exception as e:
        print(f"Error generando reporte: {e}")
        return {"report_text": "Error generando el texto."}

def pdf_node(state: GlobalState):
    print("--- 4. NODO PDF ---")
    try:
        reports_dir = "reports"
        os.makedirs(reports_dir, exist_ok=True)

        safe_filename = os.path.join(
            reports_dir,
            f"{state['topic'].replace(' ', '_')[:50]}.pdf"
        )      
          
        text = state.get("report_text", "Reporte vacío")
        
        generate_pdf.invoke({
            "report_text": text,
            "filename": safe_filename
        })
        
        print(f"PDF guardado: {safe_filename}")
        return { 
            "pdf_path": safe_filename,
            "filename": safe_filename
        }
    except Exception as e:
        print(f"Error creando PDF: {e}")
        return {"pdf_path": "error.pdf"}

def preview_node(state: GlobalState):
    print("--- 5. NODO PREVIEW ---")
    msg = AIMessage(
        content=f"""He generado el reporte sobre **{state['topic']}**.
        
        ¿Deseas enviarlo al correo **{state['email']}**? 
        
        Responde **SÍ** para confirmar o **NO** para cancelar."""
    )
    return {
        "messages": [msg]
    }

def approval_router(state: GlobalState):
    print("--- 6. ROUTER APROBACIÓN ---")
    
    messages = state.get("messages", [])
    print(f"Total mensajes en historial: {len(messages)}")
    
    if not messages:
        print("ERROR: Historial vacío en router")
        return END

    last_message = messages[-1]
    print(f"Último mensaje tipo: {type(last_message)}")
    print(f"Contenido: '{last_message.content}'")
    
    if isinstance(last_message, HumanMessage):
        content = last_message.content.lower().strip()
        
        keywords = ["si", "sí", "yes", "ok", "confirmar", "envíalo", "envialo", "dale", "bueno"]
        
        if any(x in content for x in keywords):
            print("Decisión: APROBADO -> send_email")
            return "send_email"
        else:
            print("Decisión: DENEGADO (No coincide palabras clave) -> END")
            return END
            
    print("El último mensaje NO es humano -> END")
    return END

def email_node(state: GlobalState):
    print("--- 7. NODO EMAIL ---")
    try:
        recipient = state.get("email", "N/A")
        path = state.get("pdf_path", "N/A")
        print(f"Enviando a: {recipient}, Archivo: {path}")
        
        if "@" not in recipient:
             raise ValueError("Email inválido")

        send_email.invoke({
            "recipient": recipient,
            "file_path": path
        })
        
        print("Tool de email terminó correctamente")
        return {
            "messages": [AIMessage(content="Correo enviado exitosamente.")]
        }
    except Exception as e:
        print(f"Error en nodo email: {e}")
        return {
            "messages": [AIMessage(content=f"Error enviando correo: {str(e)}")]
        }