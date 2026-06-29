"""Launch the FastAPI server."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import uvicorn
port = int(os.environ.get("PORT", 8766))
uvicorn.run("api:app", host="0.0.0.0", port=port, log_level="info")
