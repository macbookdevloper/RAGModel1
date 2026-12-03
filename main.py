import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent

load_dotenv(PROJECT_ROOT / ".env")

if __name__ == "__main__":
    uvicorn.run(
        "src.routes:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "2128")),
        reload=True,
        reload_dirs=[str(PROJECT_ROOT / "src")],
    )
