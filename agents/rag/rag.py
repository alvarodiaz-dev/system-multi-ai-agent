import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

VECTOR_PATH = os.path.join("storage", "rag_vectorstore")

def create_vectorstore_from_pdf(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    split_docs = splitter.split_documents(documents)

    for doc in split_docs:
        doc.metadata["source"] = pdf_path

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )   

    if(os.path.exists(VECTOR_PATH)):
        vectorstore = FAISS.load_local(VECTOR_PATH, embeddings, allow_dangerous_deserialization=True)
        vectorstore.add_documents(split_docs)
    else:
        vectorstore = FAISS.from_documents(split_docs, embeddings)
    
    vectorstore.save_local(VECTOR_PATH)

    return "Vectorstore creado correctamente, numero de documentos(paginas): " + str(len(documents)) + " y numero de chunks: " + str(len(split_docs))

def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )    
    return FAISS.load_local(VECTOR_PATH, embeddings, allow_dangerous_deserialization=True)
