import modal
import os
import subprocess
import whisper

app = modal.App("transcriber")

volume = modal.Volume.from_name("transcriptions", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("ffmpeg")
    .pip_install("openai-whisper")
)


@app.function(image=image, gpu="A100", volumes={"/opt/transcribe": volume})
def run(file_name: str, task: str = "translate", model_name: str = "medium"):
    model = whisper.load_model(model_name)

    path = f"/opt/transcribe/{file_name}"
    result = model.transcribe(path, task=task)

    text = result["text"]
    if isinstance(text, list):
        text = "\n".join(text)

    with open(f"/opt/transcribe/{file_name}.txt", "w") as f:
        f.write(text)
    volume.commit()
    return text


@app.local_entrypoint()
def main(file: str, task: str = "transcribe", model_name: str = "medium"):
    with modal.Volume.ephemeral() as vol:
        with vol.batch_upload() as batch:
            batch.put_file(file, file)
            print("Upload complete")
            text = run.remote(
                file_name=os.path.basename(file), task=task, model_name=model_name
            )
            subprocess.run(["modal", "volume", "get", "transcriptions", f"{file}.txt"], check=True)
            print("Transcription: ", text)


if __name__ == "__main__":
    main()
