import os
import secrets
from pathlib import Path

from flask import Flask
from flask_wtf import CSRFProtect

from engine.data_loader import REAL_PATH, SAMPLE_PATH, load_eateries


def create_app(test_config=None):
    app = Flask(__name__)
    # shortcut: with no SECRET_KEY a random one is made per start, so sessions reset on restart
    app.config.update(SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32), MAX_CONTENT_LENGTH=64 * 1024)
    app.config.update(test_config or {})
    path = Path(os.environ.get("AHATA_DATA") or (REAL_PATH if REAL_PATH.exists() else SAMPLE_PATH))
    app.config["EATERIES"] = load_eateries(path)
    app.config["SAMPLE_DATA"] = path.resolve() == SAMPLE_PATH.resolve()  # the base template shows a banner
    CSRFProtect(app)

    from .routes import bp

    app.register_blueprint(bp)
    return app
