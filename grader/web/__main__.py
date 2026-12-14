"""Start the TA web interface: `uv run python -m grader.web`."""

import os

import uvicorn

from .app import create_app

if __name__ == "__main__":
    # 127.0.0.1 by default: the page is for one TA on this machine. The container sets GRADER_HOST=0.0.0.0
    # and publishes the port on the host's 127.0.0.1 only.
    uvicorn.run(create_app(), host=os.environ.get("GRADER_HOST", "127.0.0.1"),
                port=int(os.environ.get("GRADER_PORT", "8000")), log_level="info")
