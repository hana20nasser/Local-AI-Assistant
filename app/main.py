import gradio as gr
import requests
from fastapi import FastAPI

LOCAL_OLLAMA_ENDPOINT = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5-coder:1.5b"


def generate_text(prompt: str):
    if not prompt.strip():
        return "Please enter a prompt."

    try:
        data = {
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_ctx": 4096,
                "num_predict": 2048,
                "temperature": 0.1
            }
        }

        response = requests.post(
            LOCAL_OLLAMA_ENDPOINT,
            json=data,
            timeout=300
        )

        response.raise_for_status()

        return response.json().get(
            "response", "No response found."
        )

    except Exception as e:
        return f"An error occurred: {str(e)}"


gui = gr.Interface(
    fn=generate_text,
    inputs=gr.Textbox(
        lines=4,
        label="Your Prompt",
        placeholder="Enter your coding request..."
    ),
    outputs=gr.Textbox(
        lines=15,
        label="Generated Code"
    ),
    title="Local AI Coding Assistant",
    description="Powered by Qwen2.5-Coder and Ollama"
)

app = FastAPI(title="Local AI Coding Assistant")

app = gr.mount_gradio_app(app, gui, path="/")