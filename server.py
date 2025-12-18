from fastapi import FastAPI, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel
import tempfile
import os

app = FastAPI()

# ✅ Allow Netlify frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

print("🔄 Loading Whisper-base model...")
model = WhisperModel(
    "tiny",
    device="cpu",
    compute_type="int8"
)

print("✅ Whisper-base loaded")

@app.post("/transcribe")
async def transcribe(file: UploadFile):
    # Save audio to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    segments, _ = model.transcribe(
        tmp_path,
        language="en",
        vad_filter=True,
        beam_size=1,
        temperature=0.0
    )

    os.remove(tmp_path)

    text = " ".join([seg.text for seg in segments])

    return {"text": text}
