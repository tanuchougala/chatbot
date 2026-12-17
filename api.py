
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from chatbot import generate_answer, clear_session


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

app = FastAPI(
    title="AgriSathi AI API",
    description="Multilingual conversational agriculture assistant",
    version="2.0.0"
)


# ============================================================
# 2. CORS CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ============================================================
# 3. REQUEST AND RESPONSE MODELS
# ============================================================

class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000
    )

    session_id: str = Field(
        default="default",
        min_length=1,
        max_length=100
    )


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    success: bool


class SessionResponse(BaseModel):
    session_id: str
    success: bool
    message: str


class ClearSessionRequest(BaseModel):
    session_id: str = Field(
        ...,
        min_length=1,
        max_length=100
    )


# ============================================================
# 4. HOME ROUTE
# ============================================================

@app.get("/")
def home():
    return {
        "message": "Welcome to AgriSathi AI",
        "status": "running",
        "description": "Your Friendly Farming Companion"
    }


# ============================================================
# 5. HEALTH CHECK
# ============================================================

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "AgriSathi AI"
    }


# ============================================================
# 6. CREATE A NEW CHAT SESSION
# ============================================================

@app.post("/session", response_model=SessionResponse)
def create_session():

    session_id = str(uuid4())

    return SessionResponse(
        session_id=session_id,
        success=True,
        message="New conversation session created."
    )


# ============================================================
# 7. CHAT ENDPOINT
# ============================================================

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    question = request.question.strip()
    session_id = request.session_id.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Please enter your question."
        )

    try:
        answer = generate_answer(
            question,
            session_id=session_id
        )

        return ChatResponse(
            answer=answer,
            session_id=session_id,
            success=True
        )

    except Exception as error:

        print("AgriSathi API Error:", str(error))

        raise HTTPException(
            status_code=500,
            detail="AgriSathi could not generate a response. Please try again."
        )


# ============================================================
# 8. CLEAR CHAT HISTORY
# ============================================================

@app.post("/chat/clear")
def clear_chat(request: ClearSessionRequest):

    session_id = request.session_id.strip()

    try:
        clear_session(session_id)

        return {
            "success": True,
            "session_id": session_id,
            "message": "Conversation history cleared."
        }

    except Exception as error:

        print("Clear Session Error:", str(error))

        raise HTTPException(
            status_code=500,
            detail="Unable to clear conversation."
        )
