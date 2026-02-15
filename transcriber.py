import subprocess
import os
import whisper

# Full path of ffmpeg.exe
FFMPEG_PATH = r"D:\ffmpeg-8.0.1-essentials_build\ffmpeg-8.0.1-essentials_build\bin\ffmpeg.exe"


# ==============================
# Extract audio from video
# ==============================
def extract_audio(video_path: str, audio_path: str = "temp_audio.wav") -> str:
    print("Extracting audio from video...")

    # Check video exists
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    # Check ffmpeg exists
    if not os.path.exists(FFMPEG_PATH):
        raise FileNotFoundError(f"ffmpeg not found at: {FFMPEG_PATH}")

    # Remove old audio if exists
    if os.path.exists(audio_path):
        os.remove(audio_path)

    command = [
        FFMPEG_PATH,
        "-y",
        "-i", video_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        audio_path
    ]

    subprocess.run(command, check=True)
    print("Audio extracted successfully.")

    return audio_path


# ==============================
# Transcribe audio using Whisper
# ==============================
def transcribe_audio(audio_path: str) -> str:
    print("Transcribing audio...")

    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    # Load whisper model
    model = whisper.load_model("base")

    # Transcribe
    result = model.transcribe(audio_path)

    print("Transcription completed.")
    return result["text"]
