"""Entrypoint para Hugging Face Spaces (CPU Basic ou ZeroGPU) e execução local."""
from __future__ import annotations

import os
import uvicorn

try:
    import spaces  # type: ignore

    @spaces.GPU
    def _zerogpu_ready() -> bool:
        return True
except ImportError:
    pass

from web.server import app

if __name__ == "__main__":
    port = int(os.environ.get("PORT", os.environ.get("GRADIO_SERVER_PORT", "7860")))
    uvicorn.run(app, host="0.0.0.0", port=port)
