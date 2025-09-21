from fastapi import FastAPI, HTTPException
from langchain.prompts import ChatPromptTemplate 
from langserve import add_routes 
import uvicorn
import os
from langchain_ollama import OllamaLLM
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import Dict, Any
from langsmith import Client
from langchain_core.tracers import LangChainTracer

load_dotenv()

# LangSmith Configuration
os.environ['LANGSMITH_API_KEY'] = os.getenv('LANGSMITH_API_KEY')
os.environ['LANGCHAIN_TRACING_V2'] = 'true'

# Initialize LangSmith client and tracer
langsmith_client = Client() if os.getenv('LANGSMITH_API_KEY') else None
tracer = LangChainTracer(project_name=os.getenv('LANGSMITH_PROJECT', 'langchain-gemma-demo'))

# Define request models
class TopicRequest(BaseModel):
    topic: str

app = FastAPI(
    title="Langchain Demo with Gemma 3:1B",
    description="This is a demo of Langchain with Gemma 3:1B model using Ollama.",
    version="0.1",
    openapi_url="/openapi.json",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Initialize model with error handling
try:
    model = OllamaLLM(model="gemma3:1b")
    prompt1 = ChatPromptTemplate.from_template('Write me an essay about {topic} around 100 words')
    prompt2 = ChatPromptTemplate.from_template('Write a poem about {topic} in 4 lines')
    
    # Create chains with LangSmith tracing
    essay_chain = prompt1 | model
    poem_chain = prompt2 | model
    model_available = True
    
    print(f"✅ Model initialized successfully")
    if langsmith_client:
        print(f"✅ LangSmith tracking enabled for project: {os.getenv('LANGSMITH_PROJECT')}")
    else:
        print("⚠️  LangSmith tracking disabled - set LANGSMITH_API_KEY to enable")
        
except Exception as e:
    print(f"Warning: Could not initialize Ollama model: {e}")
    print("Please make sure Ollama is running and the 'gemma3:1b' model is available")
    model_available = False
    model = None
    essay_chain = None
    poem_chain = None

# Add custom endpoints to avoid langserve schema issues
@app.post("/essay")
async def generate_essay(request: TopicRequest) -> Dict[str, Any]:
    """Generate an essay about a given topic"""
    if not model_available:
        raise HTTPException(
            status_code=503, 
            detail="Ollama model not available. Please ensure Ollama is running and the 'gemma3:1b' model is installed."
        )
    try:
        # Invoke with LangSmith tracing
        result = await essay_chain.ainvoke(
            {"topic": request.topic},
            config={"callbacks": [tracer]} if langsmith_client else {}
        )
        return {
            "essay": result, 
            "topic": request.topic,
            "model": "gemma3:1b",
            "langsmith_tracked": bool(langsmith_client)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/poem")
async def generate_poem(request: TopicRequest) -> Dict[str, Any]:
    """Generate a poem about a given topic"""
    if not model_available:
        raise HTTPException(
            status_code=503, 
            detail="Ollama model not available. Please ensure Ollama is running and the 'gemma3:1b' model is installed."
        )
    try:
        # Invoke with LangSmith tracing
        result = await poem_chain.ainvoke(
            {"topic": request.topic},
            config={"callbacks": [tracer]} if langsmith_client else {}
        )
        return {
            "poem": result, 
            "topic": request.topic,
            "model": "gemma3:1b",
            "langsmith_tracked": bool(langsmith_client)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Health check endpoint
@app.get("/health")
async def health_check():
    return {
        "status": "healthy" if model_available else "degraded",
        "ollama_available": model_available,
        "langsmith_available": bool(langsmith_client),
        "langsmith_project": os.getenv('LANGSMITH_PROJECT', 'langchain-gemma-demo'),
        "message": "Ollama model ready" if model_available else "Ollama model not available - please start Ollama and ensure 'gemma3:1b' model is installed"
    }

if __name__ == "__main__":
    uvicorn.run(app, host = 'localhost', port = 8000) 