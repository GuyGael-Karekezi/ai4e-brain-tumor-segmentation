"""Start the UI locally or on a Docker host, installing approved models if needed."""

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_ROOT = ROOT.parent / "models"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        if not os.environ.get("DEMO_USERNAME") or not os.environ.get("DEMO_PASSWORD"):
            parser.error("Set DEMO_USERNAME and DEMO_PASSWORD before exposing the server on a network.")
    required = [MODEL_ROOT / model / name
                for model in ("standard_ft_20", "context_25d_ft_20")
                for name in ("weights.pt", "model.py", "model_info.json")]
    if not all(path.is_file() for path in required):
        if not os.environ.get("MODEL_BUNDLE_URL"):
            parser.error("Install the shared UI bundle first, or set MODEL_BUNDLE_URL.")
        from install_ui_models import install_from_url
        install_from_url(os.environ["MODEL_BUNDLE_URL"])
    import uvicorn
    from app import app
    uvicorn.run(app, host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
