import os
import shutil
from fastapi import FastAPI, UploadFile, File
from contextlib import asynccontextmanager
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from psycopg_pool import AsyncConnectionPool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from graph import build_router_graph
from agents.rag.rag import create_vectorstore_from_pdf
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

class AskRequest(BaseModel):
    question: str
    user_id: str

@asynccontextmanager
async def lifespan(app: FastAPI):
    dsn = os.getenv("DATABASE_URL")
    
    connection_kwargs = {
        "autocommit": True,
        "prepare_threshold": None, 
        "row_factory": dict
    }

    async with AsyncConnectionPool(
        conninfo=dsn,
        max_size=20,
        kwargs=connection_kwargs
    ) as pool:
        checkpointer = AsyncPostgresSaver(pool)
        await checkpointer.setup()
        
        app.state.graph = build_router_graph(checkpointer) 
        
        print("Base de datos conectada y Checkpointer listo.")
        yield

app = FastAPI(lifespan=lifespan)

origins = [
    "http://localhost:3000", 
    "http://localhost:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"], 
    allow_headers=["*"],
)

@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    file_location = os.path.join("documents", "temp_" + file.filename)
    try:
        os.makedirs("documents", exist_ok=True)
        with open(file_location, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        message = create_vectorstore_from_pdf(file_location)
        return {"message": message}
    except Exception as e:
        return {"error": str(e)}

@app.post("/ask")
async def ask_question_to_ai(request: AskRequest):
    graph = app.state.graph
    config = {"configurable": {"thread_id": request.user_id}}

    print(f"\n--- Nueva Petición ---")
    print(f"User ID: {request.user_id}")

    state_snapshot = await graph.aget_state(config)

    if state_snapshot.next:
        print("Reanudando desde interrupción...")

        await graph.aupdate_state(
            config,
            {"messages": [HumanMessage(content=request.question)]}
        )

        await graph.ainvoke(None, config=config)

    else:
        print("Nueva ejecución...")
        await graph.ainvoke(
            {"messages": [HumanMessage(content=request.question)]},
            config=config,
        )

    state_snapshot = await graph.aget_state(config)
    messages = state_snapshot.values.get("messages", [])

    final_answer = messages[-1].content if messages else "Error: Memoria vacía."

    print("NEXT NODE:", state_snapshot.next)

    return {
        "question": request.question,
        "answer": final_answer,
    }

@app.get("/chat-history/{user_id}")
async def get_chat_history(user_id: str):
    graph = app.state.graph
    config = {"configurable": {"thread_id": user_id}}
    
    state_snapshot = await graph.aget_state(config)
    messages = state_snapshot.values.get("messages", [])
    
    history = []
    for msg in messages:        
        if msg.type == "human":
            history.append({
                "role": "user",
                "content": msg.content
            })
        elif msg.type == "ai":
            if msg.content and msg.content.strip():
                history.append({
                    "role": "bot",
                    "content": msg.content
                })
                
    return {"history": history}