from fastapi import FastAPI, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel
import tempfile
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 👇 DO NOT load model at startup
model = None

def get_model():
    global model
    if model is None:
        print("🔄 Loading Whisper-tiny model...")
        model = WhisperModel(
            "tiny",
            device="cpu",
            compute_type="int8"
        )
        print("✅ Whisper-tiny loaded")
    return model


@app.post("/transcribe")
async def transcribe(file: UploadFile):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    whisper = get_model()

    segments, _ = whisper.transcribe(
        tmp_path,
        language="en",
        vad_filter=True,
        beam_size=1,
        temperature=0.0
    )

    os.remove(tmp_path)

    text = " ".join([seg.text for seg in segments])
    return {"text": text}
