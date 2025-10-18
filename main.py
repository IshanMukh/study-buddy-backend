import os
import shutil
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware 
from pydantic import BaseModel
from dotenv import load_dotenv

# --- RAG/LangChain Components ---
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings 
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader 
from langchain.prompts import PromptTemplate
from langchain_core.documents import Document

# --- Configuration & Initialization ---

load_dotenv()
if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY not found. It's still needed for the final answer generation.")

UPLOAD_DIR = Path("uploaded_docs")
PERSIST_DIR = Path("vector_db")

UPLOAD_DIR.mkdir(exist_ok=True)
PERSIST_DIR.mkdir(exist_ok=True) 

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

app = FastAPI(title="Study Buddy RAG API")

# --- CORS Middleware ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Data Models ---
class Question(BaseModel):
    question: str
    document_id: str

# --- Utility Functions ---

def get_embedding_model():
    model_name = "sentence-transformers/all-MiniLM-L6-v2" 
    model_kwargs = {'device': 'cpu'}
    return HuggingFaceEmbeddings(model_name=model_name, model_kwargs=model_kwargs)

def process_and_ingest_document(file_path: Path, collection_name: str):
    print(f"Starting ingestion for: {file_path.name}")
    
    try:
        loader = PyPDFLoader(str(file_path))
        documents: List[Document] = loader.load()
    except Exception as e:
        print(f"Error loading document: {e}")
        return False

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""] 
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Original pages: {len(documents)}. Split into {len(chunks)} chunks.")

    try:
        Chroma.from_documents(
            documents=chunks,
            embedding=get_embedding_model(),
            collection_name=collection_name,
            persist_directory=str(PERSIST_DIR) 
        )
        print(f"Ingestion successful for collection '{collection_name}'. Vector store persisted.")
        return True
    except Exception as e:
        print(f"Error during local ingestion/storage: {e}")
        return False

def get_vector_store_retriever(document_id: str):
    try:
        vectorstore = Chroma(
            collection_name=document_id,
            embedding_function=get_embedding_model(),
            persist_directory=str(PERSIST_DIR)
        )
        # --- CHANGE 1: Retrieve more context ---
        # We now retrieve the top 6 most relevant chunks instead of 4.
        return vectorstore.as_retriever(search_kwargs={"k": 6})
    except Exception:
        raise HTTPException(status_code=404, detail=f"No study material found for ID: '{document_id}'.")


# --- Endpoints ---

@app.get("/")
async def root():
    return {"message": "Study Buddy RAG API is running with Local Embeddings!"}

@app.post("/upload_document")
async def upload_document(file: UploadFile = File(...)):
    file_location = UPLOAD_DIR / file.filename
    try:
        with open(file_location, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception:
        raise HTTPException(status_code=500, detail="Could not save file on server.")
    finally:
        await file.close()

    document_id = Path(file.filename).stem.replace(" ", "_").lower().replace("-", "_")
    ingestion_success = process_and_ingest_document(file_location, collection_name=document_id)

    if ingestion_success:
        os.remove(file_location) 
        return {
            "message": f"File '{file.filename}' uploaded and processed successfully!",
            "document_id": document_id,
            "chunks_stored": True,
        }
    else:
        os.remove(file_location) 
        raise HTTPException(status_code=500, detail="RAG ingestion failed with local model. Check backend logs.")


@app.post("/ask_question")
async def ask_question(query: Question):
    try:
        retriever = get_vector_store_retriever(query.document_id)
    except HTTPException as e:
        raise e
    except Exception:
        raise HTTPException(status_code=500, detail="Failed to initialize RAG retriever.")
    
    retrieved_docs = retriever.invoke(query.question)
    
    context = "\n---\n".join([doc.page_content for doc in retrieved_docs])
    
    # --- CHANGE 2: A much better, more detailed prompt ---
    # This new prompt encourages the AI to be helpful and comprehensive.
    RAG_PROMPT = PromptTemplate(
        template="""You are a helpful study assistant. Your role is to help users understand topics by 
        answering their questions based on the provided study material.

        INSTRUCTIONS:
        - Provide a comprehensive and detailed answer to the user's question.
        - Base your answer strictly on the following context.
        - If the context does not contain the answer, clearly state that the information is not available in the study material.
        - Explain the concept as if you were a helpful tutor.
        
        CONTEXT:
        {context}
        
        QUESTION:
        {question}
        
        ANSWER:""",
        input_variables=["context", "question"],
    )
    
    final_prompt = RAG_PROMPT.format(context=context, question=query.question)
    
    try:
        response = llm.invoke(final_prompt)
        ai_answer = response.content
    except Exception as e:
        print(f"LLM call failed: {e}")
        raise HTTPException(status_code=500, detail="Error communicating with the LLM. Check your API key or network.")

    return {
        "answer": ai_answer,
        "source_chunks_count": len(retrieved_docs),
        "question": query.question,
    }


