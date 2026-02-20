import os
import shutil
from fastapi import FastAPI, UploadFile, File
from graph import build_router_graph
from agents.rag.rag import create_vectorstore_from_pdf
from langchain.messages import HumanMessage

app = FastAPI()

graph = build_router_graph()

@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        file_location = os.path.join(
            "documents", "temp_" + file.filename
        )

        with open(file_location, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        message = create_vectorstore_from_pdf(file_location)

        return {"message": message}
    except Exception as e:
        return {"error": str(e)}
    
@app.post("/ask")
async def ask_question_to_ai(question: str):
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content=question)]},
        config={"configurable": {"thread_id": "user_1"}}
    )

    finalMessage = result["messages"][-1].content

    return {
        "question": question,
        "answer": finalMessage
    }

