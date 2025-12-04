from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx
import logging

# Setup logging untuk debugging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# CORS - Allow all untuk development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Atau ["http://localhost:3000"] untuk production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OLLAMA_URL = "http://localhost:11434/api/generate"

# Gunakan Pydantic untuk validasi
class ChatRequest(BaseModel):
    prompt: str

@app.get("/")
async def root():
    """Health check endpoint"""
    return {"status": "ok", "message": "FastAPI is running"}

@app.post("/chat")
async def chat(payload: ChatRequest):
    logger.info(f"📨 Received prompt: {payload.prompt[:50]}...")
    
    body = {
        "model": "llama3.2:3b",
        "prompt": payload.prompt,
        "stream": False
    }

    try:
        logger.info("🔄 Sending request to Ollama...")
        
        # Tambahkan timeout 120 detik
        async with httpx.AsyncClient(timeout=120.0) as client:
            res = await client.post(OLLAMA_URL, json=body)
            
            # Raise error jika status bukan 200
            res.raise_for_status()
            data = res.json()
        
        logger.info("✅ Response received from Ollama")
        response_text = data.get("response", "")
        
        if not response_text:
            logger.warning("⚠️ Empty response from Ollama")
            
        return {"response": response_text}
    
    except httpx.TimeoutException:
        logger.error("⏱️ Ollama request timeout")
        raise HTTPException(
            status_code=504, 
            detail="Ollama took too long to respond. Try a shorter prompt."
        )
    
    except httpx.ConnectError:
        logger.error("❌ Cannot connect to Ollama")
        raise HTTPException(
            status_code=503, 
            detail="Cannot connect to Ollama. Make sure it's running on port 11434."
        )
    
    except httpx.HTTPStatusError as e:
        logger.error(f"❌ Ollama HTTP error: {e.response.status_code}")
        raise HTTPException(
            status_code=502,
            detail=f"Ollama error: {e.response.status_code}"
        )
    
    except Exception as e:
        logger.error(f"❌ Unexpected error: {str(e)}")
        raise HTTPException(
            status_code=500, 
            detail=f"Internal server error: {str(e)}"
        )

# Optional: Test endpoint untuk cek koneksi Ollama
@app.get("/health/ollama")
async def check_ollama():
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            res = await client.get("http://localhost:11434/api/tags")
            return {"status": "ok", "ollama": "connected"}
    except:
        return {"status": "error", "ollama": "disconnected"}