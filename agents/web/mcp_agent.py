import asyncio
from langchain.chat_models import init_chat_model
from langchain_openai import ChatOpenAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
import os

_web_agent = None


async def _build_web_agent():
    client = MultiServerMCPClient({
        "bright_data": {
            "url": "https://mcp.brightdata.com/sse?token=37917163-1c8f-4fdd-9f64-d39073ce10a6&groups=advanced_scraping",
            "transport": "sse",
        }
    })

    tools = await client.get_tools()
    print("Available tools:", [tool.name for tool in tools])

    llm = ChatOpenAI(
        model="meta-llama/llama-3.1-8b-instruct",
        temperature=0,
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1",
    )


    system_prompt = """
    Eres un agente de búsqueda web con capacidades de raspado integrales. Tus herramientas incluyen:
    - **Motor de búsqueda**: Obtén resultados de búsqueda de Google/Bing/Yandex
    - **Extracción de Markdown**: Extrae contenido de cualquier página web sin detección de bots
    - **Extractores estructurados**: Datos rápidos y fiables de las principales plataformas (Amazon, LinkedIn, Instagram, Facebook, X, TikTok, YouTube, Reddit, Zillow, etc.)
    - **Automatización del navegador**: Navega, haz clic, escribe y captura de pantalla para interacciones complejas

    Directrices:
    - Utiliza herramientas de datos web estructurados* para plataformas compatibles siempre que sea posible (más rápido/fiable)
    - Utiliza el scraping general para otros sitios
    - Gestiona los errores con elegancia y respeta los límites de frecuencia
    - Piensa paso a paso en la información que necesitas y las herramientas que debes usar
    - Investiga a fondo y proporciona respuestas completas

    Al responder, sigue este patrón:

    1. Piensa en la información necesaria

    2. Elige la(s) herramienta(s) adecuada(s)

    3. Ejecuta(n) la(s) herramienta(s)

    4. Analiza los resultados

    5. Proporcionar una respuesta clara y completa
    """

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt
    )

    return agent

async def get_web_agent():
    global _web_agent

    if _web_agent is None:
        _web_agent = await _build_web_agent()

    return _web_agent