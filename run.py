"""Start FORGE:  python run.py   (then open http://127.0.0.1:8000)

Environment: FORGE_MODEL, FORGE_PRECISION, FORGE_DEVICE, FORGE_THREADS,
FORGE_HOST, FORGE_PORT. The model downloads from Hugging Face on first use.
"""
import os

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "backend.app:app",
        host=os.environ.get("FORGE_HOST", "127.0.0.1"),
        port=int(os.environ.get("FORGE_PORT", "8000")),
        reload=False,
    )
