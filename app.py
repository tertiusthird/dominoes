"""Entrypoint para Hugging Face Spaces (ZeroGPU ou CPU Basic) e execução local."""
from __future__ import annotations

import os

os.environ["GRADIO_SSR_MODE"] = "false"

try:
    import spaces  # type: ignore
    import gradio as gr
except ImportError:
    spaces = None  # type: ignore
    gr = None  # type: ignore

import uvicorn

from web.server import app

if spaces is not None and gr is not None:
    @spaces.GPU(duration=5)
    def _zerogpu_status() -> str:
        return "PPO-256 Dominó Pernambucano pronto!"

    with gr.Blocks(title="Dominó PPO-256 Status") as demo:
        _btn = gr.Button("Status")
        _out = gr.Textbox()
        _btn.click(fn=_zerogpu_status, outputs=_out)

    demo.queue()
    app = gr.mount_gradio_app(app, demo, path="/gradio")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
