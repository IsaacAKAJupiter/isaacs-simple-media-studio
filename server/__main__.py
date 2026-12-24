"""Start the studio: python -m server"""

import os

if __name__ == "__main__":  # the tracking process imports this file too
    import uvicorn

    host = os.environ.get("STUDIO_BIND", "127.0.0.1")
    port = int(os.environ.get("STUDIO_PORT", "8420"))
    print(f"Isaac's Simple Media Studio: http://localhost:{port}")
    uvicorn.run("server.app:app", host=host, port=port, log_level="warning")
