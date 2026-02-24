from agents.router.router import GlobalState
from langchain_core.messages import AIMessage
from langgraph.graph import END
from agents.pdf_generator_agent.tools.tools import generate_pdf,generate_report,search_web_serper, send_email
from pydantic import BaseModel, Field
from langchain_openai.chat_models import ChatOpenAI

class PdfParams(BaseModel):
    topic: str = Field(description="Tema del reporte")
    email: str = Field(description="Email del destinatario")

def extraction_node(state: GlobalState):
    llm = ChatOpenAI(model="gpt-5-nano", temperature=0)
    structured_llm = llm.with_structured_output(PdfParams)
    
    last_msg = state["messages"][-1].content
    params = structured_llm.invoke(f"Extrae el tema y el email de esta solicitud: {last_msg}")
    
    return {
        "topic": params.topic,
        "email": params.email
    }

def search_node(state: GlobalState):
    result = search_web_serper.invoke(state["topic"])
    return{
        "web_content": result
    }

def report_node(state: GlobalState):
    result = generate_report.invoke({
        "topic": state["topic"],
        "web_content": state["web_content"]
    })

    return{
        "report_text": result
    }

def pdf_node(state: GlobalState):

    filename = f"{state['topic']}.pdf"

    generate_pdf.invoke({
        "report_text": state["report_text"],
        "filename": filename
    })

    return{ 
        "pdf_path": filename,
        "filename": filename
    }


def preview_node(state: GlobalState):
    return{
        "messages": [
            AIMessage(
                content= f"""
                Aquí está el resumen del reporte:

                {state['report_text'][:1000]}

                ¿Deseas enviarlo al correo {state['email']}?
                Responde SI o NO.
                """
            )
        ]
    }

def approval_router(state: GlobalState):
    last_message = state["messages"][-1].content.lower()

    if any(word in last_message for word in ["si","sí","confirmo","ok"]):
        return "send_email"
    else:
        return END
    
def email_node(state: GlobalState):

    send_email.invoke({
        "recipient": state["email"],
        "file_path": state["pdf_path"]
    })

    return{}