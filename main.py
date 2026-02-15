import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from transcriber import extract_audio, transcribe_audio
from summarizer import summarize_text
from utils import chunked_summarize


def video_to_summary(
    video_path: str,
    model_size: str = "base",
    summarizer_model_name: str = "facebook/bart-large-cnn",
    use_chunking: bool = False
) -> str:

    audio_path = "temp_audio.wav"

    try:
        # Step 1: Extract audio
        print("Extracting audio from video...")
        extract_audio(video_path, audio_path)

        # Step 2: Speech to text
        print("Transcribing audio...")
        transcript = transcribe_audio(audio_path)

        # Step 3: Summarization
        print("Generating summary...")

        if use_chunking:
            final_summary = chunked_summarize(
                text=transcript,
                summarize_func=lambda txt: summarize_text(txt),
                
                max_chunk_size=2000
            )
        else:
            final_summary = summarize_text(transcript),
            

        return final_summary

    finally:
        # Step 4: Always delete temp audio
        if os.path.exists(audio_path):
            os.remove(audio_path)
            print("Temporary audio deleted.")


# ================= MAIN EXECUTION =================
if __name__ == "__main__":

    video_file = "What_is_Artificial_Intelligence_Quick_Learner_144P.mp4"

    if not os.path.exists(video_file):
        print("Video file not found!")
    else:
        summary_output = video_to_summary(
            video_file,
            model_size="base",
            summarizer_model_name="facebook/bart-large-cnn",
            use_chunking=True
        )

        print("\n=== FINAL SUMMARY ===\n")
        print(summary_output)
