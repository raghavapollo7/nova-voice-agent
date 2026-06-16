"""
Nova Voice Agent — FastAPI Backend
Pipeline: Speech-to-Text (Whisper) → LLM Reasoning (GPT-4o) → Text-to-Speech (ElevenLabs)

Endpoints:
  POST /transcribe  — audio blob  → transcript text
  POST /chat        — transcript  → LLM reply + updated history
  POST /speak       — text        → streamed audio/mpeg
  GET  /voices      — list available ElevenLabs voices
  GET  /            — serve the single-file frontend
"""

from pathlib import Path
from typing import List, Optional

import httpx
import os
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

# ── Load environment variables from .env ────────────────────────────────────
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")  # Rachel

# Fail fast if keys are missing — no point starting without them
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY not found. Add it to your .env file.")
if not ELEVENLABS_API_KEY:
    raise RuntimeError("ELEVENLABS_API_KEY not found. Add it to your .env file.")

# ── App setup ───────────────────────────────────────────────────────────────
app = FastAPI(title="Nova Voice Agent")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

HERE = Path(__file__).parent  # Used to locate index.html

# ── System prompt — defines the assistant's persona ─────────────────────────
SYSTEM_PROMPT = {
    "role": "system",
    "content": (
        "You are Nova, a concise and helpful voice assistant. "
        "Keep responses under 3 sentences unless the user asks for detail. "
        "Be warm, clear, and conversational — your words will be spoken aloud. "
        "Avoid markdown formatting, bullet points, or code blocks since this "
        "is a voice conversation."
    ),
}


# ── Request/response schemas ────────────────────────────────────────────────
class Message(BaseModel):
    role: str       # "user" or "assistant"
    content: str

class ChatRequest(BaseModel):
    transcript: str
    history: List[Message] = []

class SpeakRequest(BaseModel):
    text: str
    voice_id: Optional[str] = None


# ═══════════════════════════════════════════════════════════════════════════
# ENDPOINT 1: Speech-to-Text  —  Audio blob → Whisper API → transcript
# ═══════════════════════════════════════════════════════════════════════════
@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    """Accept an audio blob from the browser and return the transcript."""
    audio_bytes = await audio.read()

    # Infer file extension from the content type the browser sends
    ct = audio.content_type or "audio/webm"
    ext = "wav" if "wav" in ct else "webm"

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            "https://api.openai.com/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
            files={"file": (f"recording.{ext}", audio_bytes, ct)},
            data={"model": "whisper-1"},
        )

    if resp.status_code != 200:
        raise HTTPException(resp.status_code, detail=f"Whisper error: {resp.text}")

    return {"transcript": resp.json().get("text", "")}


# ═══════════════════════════════════════════════════════════════════════════
# ENDPOINT 2: LLM Chat  —  transcript + history → GPT-4o → reply
# ═══════════════════════════════════════════════════════════════════════════
@app.post("/chat")
async def chat(req: ChatRequest):
    """Send the user's transcript plus conversation history to GPT-4o."""
    # Trim history to last 10 turns to manage token usage
    trimmed = req.history[-10:]

    # Build the messages array: system prompt → history → new user message
    messages = [SYSTEM_PROMPT]
    messages.extend([m.model_dump() for m in trimmed])
    messages.append({"role": "user", "content": req.transcript})

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENAI_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": "gpt-4o",
                "messages": messages,
                "max_tokens": 512,
            },
        )

    if resp.status_code != 200:
        raise HTTPException(resp.status_code, detail=f"GPT-4o error: {resp.text}")

    reply = resp.json()["choices"][0]["message"]["content"]

    # Return the reply plus the full updated history
    updated = [m.model_dump() for m in trimmed] + [
        {"role": "user", "content": req.transcript},
        {"role": "assistant", "content": reply},
    ]
    return {"reply": reply, "history": updated}


# ═══════════════════════════════════════════════════════════════════════════
# ENDPOINT 3: Text-to-Speech  —  text → ElevenLabs → streamed audio
# ═══════════════════════════════════════════════════════════════════════════
@app.post("/speak")
async def speak(req: SpeakRequest):
    """Stream TTS audio from ElevenLabs back to the browser."""
    voice = req.voice_id or ELEVENLABS_VOICE_ID

    async def generate():
        async with httpx.AsyncClient(timeout=30.0) as client:
            async with client.stream(
                "POST",
                f"https://api.elevenlabs.io/v1/text-to-speech/{voice}/stream",
                headers={
                    "xi-api-key": ELEVENLABS_API_KEY,
                    "Content-Type": "application/json",
                },
                json={
                    "text": req.text,
                    "model_id": "eleven_multilingual_v2",
                    "voice_settings": {
                        "stability": 0.5,
                        "similarity_boost": 0.75,
                    },
                },
            ) as r:
                if r.status_code != 200:
                    body = await r.aread()
                    raise HTTPException(r.status_code, detail=body.decode())
                async for chunk in r.aiter_bytes(1024):
                    yield chunk

    return StreamingResponse(generate(), media_type="audio/mpeg")


# ═══════════════════════════════════════════════════════════════════════════
# ENDPOINT 4: Voice List  —  proxy ElevenLabs /v1/voices
# ═══════════════════════════════════════════════════════════════════════════
@app.get("/voices")
async def get_voices():
    """Return the list of available ElevenLabs voices for the UI dropdown."""
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(
            "https://api.elevenlabs.io/v1/voices",
            headers={"xi-api-key": ELEVENLABS_API_KEY},
        )

    if resp.status_code != 200:
        raise HTTPException(resp.status_code, detail="Failed to fetch voices")

    voices = resp.json().get("voices", [])
    return {
        "voices": [
            {"voice_id": v["voice_id"], "name": v["name"]}
            for v in voices
        ]
    }


# ── Serve the single-file frontend ─────────────────────────────────────────
@app.get("/")
async def root():
    return FileResponse(HERE / "index.html")
