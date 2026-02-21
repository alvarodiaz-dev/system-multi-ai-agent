import os
import shutil
from fastapi import FastAPI, UploadFile, File
from graph import build_router_graph
from agents.rag.rag import create_vectorstore_from_pdf
from langchain_core.messages import HumanMessage
from contextlib import asynccontextmanager
from pydantic import BaseModel
from dotenv import load_dotenv
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver


class AskRequest(BaseModel):
    question: str
    user_id: str


load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    dsn = os.getenv("DATABASE_URL")

    conn = await AsyncConnection.connect(
        dsn,
        autocommit=True,
        row_factory=dict_row,
        prepare_threshold=None,
    )

    checkpointer = AsyncPostgresSaver(conn)

    try:
        await checkpointer.setup()

        app.state.memory = checkpointer
        app.state.graph = build_router_graph(checkpointer) 

        yield
    finally:
        if hasattr(checkpointer, "aclose"):
            await checkpointer.aclose()
        await conn.close()


app = FastAPI(lifespan=lifespan)


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    file_location = os.path.join("documents", "temp_" + file.filename)
    try:
        with open(file_location, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        message = create_vectorstore_from_pdf(file_location)
        return {"message": message}
    except Exception as e:
        return {"error": str(e)}


@app.post("/ask")
async def ask_question_to_ai(request: AskRequest):
    graph = app.state.graph

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content=request.question)]},
        config={"configurable": {"thread_id": request.user_id}},
    )

    return {
        "question": request.question,
        "answer": result["messages"][-1].content,
    }