import modal
import os
import subprocess

app = modal.App("transcriber")
model_cache = modal.Volume.from_name("whisper-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("ffmpeg")
    .pip_install("openai-whisper")
)


def download_video(url: str):
    import yt_dlp

    out_file = "file.mp4"

    ydl_opts = {
        "outtmpl": "file.%(ext)s",
        "format": "bestvideo+bestaudio/best",
        "merge_output_format": "mp4",
        "quiet": False,
    }

    # Remove existing file if it exists
    if os.path.exists(out_file):
        os.remove(out_file)

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    return out_file


def write_srt(segments, out_path: str):
    def format_time(seconds: float):
        millis = int(seconds * 1000)
        hours, remainder = divmod(millis, 3600 * 1000)
        minutes, remainder = divmod(remainder, 60 * 1000)
        seconds, millis = divmod(remainder, 1000)
        return f"{hours:02}:{minutes:02}:{seconds:02},{millis:03}"

    with open(out_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, start=1):
            start = format_time(seg["start"])
            end = format_time(seg["end"])
            text = seg["text"].strip()
            f.write(f"{i}\n{start} --> {end}\n{text}\n\n")


@app.function(
    image=image,
    gpu="A100",
    volumes={"/root/.cache/whisper": model_cache},
)
def transcribe_and_burn(
    file_bytes: bytes,
    file_name: str,
    task: str = "translate",
    model_name: str = "medium",
):
    import whisper

    tmp_video = f"/tmp/{file_name}"
    with open(tmp_video, "wb") as f:
        f.write(file_bytes)

    model = whisper.load_model(model_name)
    result = model.transcribe(tmp_video, task=task)

    return result


@app.local_entrypoint()
def main(url: str, task: str = "transcribe", model: str = "large"):
    print("Downloading...")
    file = download_video(url)
    print(f"Download complete")

    with open(file, "rb") as f:
        data = f.read()

    result = transcribe_and_burn.remote(data, file, task, model)

    out = "out"
    os.makedirs(out, exist_ok=True)

    srt_path = os.path.splitext(file)[0] + ".srt"
    write_srt(result["segments"], f"{out}/{srt_path}")
    print(f"SRT file saved: {out}/{srt_path}")

    out_video = os.path.splitext(file)[0] + "_subbed.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-i",
            file,
            "-i",
            f"{out}/{os.path.basename(srt_path)}",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-c:s",
            "mov_text",
            "-map",
            "0",
            "-map",
            "1",
            f"{out}/{os.path.basename(out_video)}",
        ],
        check=True,
    )
    print(f"Video with subtitles saved: {out}/{out_video}")

    txt_path = os.path.splitext(file)[0] + ".txt"

    text = result["text"]
    if isinstance(text, list):
        text = "\n".join(text)

    with open(f"{out}/{txt_path}", "w", encoding="utf-8") as f:
        f.write(text)

    print(f"Transcript text saved: {out}/{txt_path}")
