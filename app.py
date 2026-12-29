"""WeatherVision AI: classify the weather in a photo with a trained Orange model.

Run:      python -m streamlit run app.py
Install:  pip install streamlit Orange3 Orange3-ImageAnalytics PyQt6 PyQt6-WebEngine

Put the model (.pkcls or .pkl) next to this file, or in a "models" or "Weather" folder.
The app picks the image embedder that fits the model. If the model's size doesn't settle
it, set WEATHER_EMBEDDER to the embedder chosen in Orange's Image Embedding widget.
"""

import base64
import html
import io
import logging
import os
import pickle
import re
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st
from Orange.base import Model
from Orange.data import ContinuousVariable, Domain, Table
from PIL import Image, ImageOps

log = logging.getLogger("weathervision")

HISTORY_SHOWN = 3
PREVIEW_SIZE = (1400, 1400)
DEFAULT_EMBEDDER = "inception-v3"

# Number of features -> the Orange embedder that produces that many.
EMBEDDER_BY_SIZE = {
    960: "inceptionnext_atto-local",
    1000: "squeezenet",
    2304: "inceptionnext_tiny-local",
}


# ------------------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------------------
st.set_page_config(
    page_title="WeatherVision AI",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ------------------------------------------------------------
# WEATHER THEMES
# ------------------------------------------------------------
WEATHER_THEMES = {
    "rain": {
        "symbol": "🌧️",
        "name": "Rainy",
        "start": "#102A43",
        "end": "#1D4E89",
        "accent": "#7DD3FC",
        "glow": "rgba(125, 211, 252, .22)",
        "description": "The image is classified as rainy weather.",
    },
    "storm": {
        "symbol": "⛈️",
        "name": "Stormy",
        "start": "#17132F",
        "end": "#493267",
        "accent": "#FDE68A",
        "glow": "rgba(250, 204, 21, .18)",
        "description": "The image is classified as stormy weather.",
    },
    "snow": {
        "symbol": "❄️",
        "name": "Snowy",
        "start": "#24445A",
        "end": "#668EAA",
        "accent": "#E0F2FE",
        "glow": "rgba(255, 255, 255, .24)",
        "description": "The image is classified as snowy weather.",
    },
    "fog": {
        "symbol": "🌫️",
        "name": "Foggy",
        "start": "#354553",
        "end": "#718493",
        "accent": "#E2E8F0",
        "glow": "rgba(226, 232, 240, .20)",
        "description": "The image is classified as foggy or misty weather.",
    },
    "sunrise": {
        "symbol": "🌅",
        "name": "Sunrise",
        "start": "#713B36",
        "end": "#C77D35",
        "accent": "#FDE68A",
        "glow": "rgba(254, 215, 170, .22)",
        "description": "The image is classified as a sunrise scene.",
    },
    "sunset": {
        "symbol": "🌇",
        "name": "Sunset",
        "start": "#39245D",
        "end": "#A95370",
        "accent": "#FED7AA",
        "glow": "rgba(255, 209, 148, .22)",
        "description": "The image is classified as a sunset scene.",
    },
    "cloud": {
        "symbol": "☁️",
        "name": "Cloudy",
        "start": "#26394A",
        "end": "#526D82",
        "accent": "#E2E8F0",
        "glow": "rgba(226, 232, 240, .18)",
        "description": "The image is classified as cloudy weather.",
    },
    "sun": {
        "symbol": "☀️",
        "name": "Sunny",
        "start": "#075985",
        "end": "#D18B32",
        "accent": "#FEF08A",
        "glow": "rgba(254, 240, 138, .24)",
        "description": "The image is classified as sunny or clear weather.",
    },
    "default": {
        "symbol": "🌤️",
        "name": "Weather",
        "start": "#173B67",
        "end": "#32658E",
        "accent": "#BAE6FD",
        "glow": "rgba(135, 206, 250, .20)",
        "description": "Your image has been analyzed.",
    },
}


def get_weather_theme(label=None):
    """Choose a visual theme based on the model's predicted class."""
    if not label:
        return WEATHER_THEMES["default"]

    text = str(label).strip().lower()

    if any(word in text for word in ("storm", "thunder", "lightning")):
        key = "storm"
    elif any(word in text for word in ("snow", "blizzard", "ice", "frost", "sleet")):
        key = "snow"
    elif any(word in text for word in ("rain", "drizzle", "shower", "wet")):
        key = "rain"
    elif any(word in text for word in ("fog", "mist", "haze", "smog")):
        key = "fog"
    elif any(word in text for word in ("sunrise", "dawn")):
        key = "sunrise"
    elif any(word in text for word in ("sunset", "dusk", "evening")):
        key = "sunset"
    elif any(word in text for word in ("cloud", "overcast", "gloomy")):
        key = "cloud"
    elif any(word in text for word in ("sun", "shine", "clear", "bright")):
        key = "sun"
    else:
        key = "default"

    return WEATHER_THEMES[key]


# ------------------------------------------------------------
# ERRORS
# ------------------------------------------------------------
class AppError(Exception):
    """A problem the user can act on: what happened, and what to do next."""

    def __init__(self, title, fix, retry=False):
        super().__init__(title)
        self.title = title
        self.fix = fix
        self.retry = retry


# ------------------------------------------------------------
# MODEL
# ------------------------------------------------------------
def unpack_model(raw):
    """Unpickle an Orange classifier. Only use with files you trust."""
    try:
        obj = pickle.loads(raw)
    except ModuleNotFoundError as error:
        raise AppError(
            "The model needs a package that isn't installed",
            f"Install the package that provides “{error.name}”, then restart the app.",
        ) from error
    except Exception as error:
        log.exception("Could not unpickle the model")
        raise AppError(
            "The model file couldn't be opened",
            "It may be damaged, or saved with a different version of Orange or "
            "scikit-learn. Save it again from Orange with the versions installed here.",
        ) from error

    options = [obj]
    if isinstance(obj, dict):
        options = [obj.get(key) for key in ("model", "classifier", "learner")]

    for option in options:
        if isinstance(option, Model) and option.domain is not None:
            target = option.domain.class_var
            if target is not None and target.is_discrete:
                return option

    raise AppError(
        "This file isn't a weather classifier",
        "Use Orange's Save Model widget on a trained classification model.",
    )


@st.cache_resource(show_spinner=False)
def load_model_file(path, modified):
    """`modified` is part of the cache key, so a replaced file is reloaded."""
    return unpack_model(Path(path).read_bytes())


def model_candidates():
    configured = os.getenv("WEATHER_MODEL")
    if configured:
        return [Path(configured).expanduser()]

    here = Path(__file__).resolve().parent
    found = []
    for folder in (here / "Weather", here, here / "models", Path.cwd() / "Weather", Path.cwd()):
        for pattern in ("*.pkcls", "*.pkl"):
            for path in sorted(folder.glob(pattern)):
                if path.resolve() not in found:
                    found.append(path.resolve())
    return found


def find_model():
    """Return the first usable model, or None when there are no model files."""
    first_error = None
    for path in model_candidates():
        try:
            return load_model_file(str(path), path.stat().st_mtime_ns)
        except OSError:
            log.exception("Could not read %s", path)
            error = AppError(
                "The model file couldn't be read",
                f"Check that {path.name} exists and that the app may read it.",
            )
        except AppError as caught:
            error = caught
        first_error = first_error or error

    if first_error:
        raise first_error
    return None


# ------------------------------------------------------------
# PREDICTION WITH ORANGE
# ------------------------------------------------------------
def is_raw_embedding(attributes):
    """True for the untouched n0, n1, n2, ... columns of Orange's Image Embedding."""
    return [a.name for a in attributes] == [f"n{i}" for i in range(len(attributes))]


def choose_embedder(model):
    """Pick the embedder the model was trained with, from its number of features."""
    attributes = model.original_domain.attributes
    if is_raw_embedding(attributes) and len(attributes) in EMBEDDER_BY_SIZE:
        return EMBEDDER_BY_SIZE[len(attributes)]
    return os.getenv("WEATHER_EMBEDDER", DEFAULT_EMBEDDER)


def is_local(embedder_name):
    return embedder_name == "squeezenet" or embedder_name.endswith("-local")


def prepare_local_network(embedder_name):
    """Download a local network once. Orange's widget does this; its Python API doesn't."""
    from orangecontrib.imageanalytics.image_embedder import MODELS

    network = MODELS.get(embedder_name, {}).get("model")
    if not hasattr(network, "is_cached") or network.is_cached():
        return
    try:
        network.download_from_hf()
    except Exception as error:
        log.exception("Could not download %s", embedder_name)
        raise AppError(
            "The image network couldn't be downloaded",
            f"“{embedder_name}” is downloaded once from huggingface.co. Check that your "
            "network allows that site, then try again.",
            retry=True,
        ) from error


@st.cache_data(show_spinner=False, max_entries=64)
def embed_image(image_bytes, suffix, embedder_name):
    """Turn a photo into the feature vector the Orange model was trained on.

    The original file is passed on untouched because Orange did the same during
    training. There is deliberately no fallback to another network: its features
    would have the right length but different meaning, and give wrong answers.
    """
    try:
        import os, sys, types
        cache_root = "/tmp/orange_cache"
        os.makedirs(cache_root, exist_ok=True)
        if "Orange.canvas.config" not in sys.modules:
            cfg = types.ModuleType("Orange.canvas.config")
            cfg.cache_dir = lambda *args, **kwargs: cache_root
            sys.modules["Orange.canvas.config"] = cfg
        if "AnyQt.QtCore" not in sys.modules:
            qtcore = types.ModuleType("AnyQt.QtCore")
            class _QStandardPaths:
                GenericDataLocation = 0
                TempLocation = 1
                CacheLocation = 2
                AppDataLocation = 3
                AppLocalDataLocation = 4
                @staticmethod
                def writableLocation(_location):
                    return cache_root
            qtcore.QStandardPaths = _QStandardPaths
            sys.modules["AnyQt.QtCore"] = qtcore
            anyqt = sys.modules.get("AnyQt") or types.ModuleType("AnyQt")
            anyqt.QtCore = qtcore
            sys.modules["AnyQt"] = anyqt
        from orangecontrib.imageanalytics.image_embedder import ImageEmbedder
    except ImportError as error:
        log.exception("Orange3-ImageAnalytics could not be imported")
        raise AppError(
            "Orange's image tools aren't available",
            "Run: pip install Orange3-ImageAnalytics PyQt6 PyQt6-WebEngine, "
            "then restart the app. Without PyQt they can't start.",
        ) from error

    prepare_local_network(embedder_name)

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as file:
        file.write(image_bytes)
    try:
        result = ImageEmbedder(model=embedder_name)([file.name])[0]
    except ValueError as error:
        log.exception("Embedder rejected the request")
        raise AppError(
            f"The embedder “{embedder_name}” can't be used",
            "Set WEATHER_EMBEDDER to an embedder your version of Orange supports.",
        ) from error
    except Exception as error:
        log.exception("Embedding failed")
        raise AppError(
            "The photo couldn't be analyzed",
            f"“{embedder_name}” failed on this computer. The command window shows why."
            if is_local(embedder_name)
            else "The app couldn't reach Orange's image service. Check the internet "
            "connection and try again.",
            retry=True,
        ) from error
    finally:
        Path(file.name).unlink(missing_ok=True)

    if result is None or len(result) == 0:
        raise AppError(
            "The photo couldn't be analyzed",
            f"“{embedder_name}” didn't return a result. Try again in a moment.",
            retry=True,
        )
    return np.asarray(result, dtype=float).reshape(1, -1)


def build_table(features, model, embedder_name):
    """Label the features as Orange does and refuse any that don't fit the model."""
    needed = model.original_domain.attributes
    size = features.shape[1]
    names = [f"n{i}" for i in range(size)]
    missing = [a.name for a in needed if a.compute_value is None and a.name not in names]

    # A shorter model would also accept the first part of a longer embedding, and
    # then give confident nonsense. So the sizes must match exactly.
    if (is_raw_embedding(needed) or missing) and len(needed) != size:
        raise AppError(
            "The model and the image embedder don't match",
            f"The model was trained on {len(needed)} features and “{embedder_name}” gives "
            f"{size}. Set WEATHER_EMBEDDER to the embedder used in Orange.",
        )
    if missing:
        names = [a.name for a in needed]  # Renamed columns: match by position.

    domain = Domain([ContinuousVariable(n) for n in names], model.domain.class_vars)
    return Table.from_numpy(domain, features, np.full((1, 1), np.nan))


def predict_weather(image_bytes, suffix, model, embedder_name):
    features = embed_image(image_bytes, suffix, embedder_name)
    table = build_table(features, model, embedder_name)
    try:
        value = float(model(table, Model.Value)[0])
    except Exception as error:
        log.exception("Prediction failed")
        raise AppError(
            "The model couldn't classify this photo",
            "It may have been saved with other versions of Orange or scikit-learn. "
            "The command window has the details.",
        ) from error
    if not np.isfinite(value):
        raise AppError("The model gave no answer", "Try a different photo.")
    return model.domain.class_var.values[int(value)]


# ------------------------------------------------------------
# IMAGES
# ------------------------------------------------------------
def data_uri(raw, mime):
    return f"data:{mime};base64,{base64.b64encode(raw).decode()}"


@st.cache_data(show_spinner=False, max_entries=16)
def read_photo(image_bytes):
    """Validate a photo. Returns its file suffix and an upright preview."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            suffix = f".{(image.format or 'png').lower()}"
            image.draft("RGB", PREVIEW_SIZE)  # Decode large JPEGs quickly.
            preview = ImageOps.exif_transpose(image).convert("RGBA")
    except Exception as error:
        raise AppError(
            "This photo couldn't be opened",
            "The file may be damaged or too large. Try another JPG, PNG, WEBP or BMP.",
        ) from error

    preview.thumbnail(PREVIEW_SIZE)
    flat = Image.new("RGB", preview.size, "white")
    flat.paste(preview, mask=preview.getchannel("A"))
    buffer = io.BytesIO()
    flat.save(buffer, "JPEG", quality=86)
    return suffix, data_uri(buffer.getvalue(), "image/jpeg")


# ------------------------------------------------------------
# VISUAL DESIGN
# ------------------------------------------------------------
def show_html(markup, target=st):
    # Indented lines and blank lines would make Markdown show the rest as code or text.
    target.markdown(re.sub(r"\n\s*", "\n", markup.strip()), unsafe_allow_html=True)


def apply_styles(theme, target=st):
    show_html(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {{
            --accent: {theme["accent"]};
            --text-main: #F8FAFC;
            --text-muted: #CBD5E1;
            --panel: rgba(10, 25, 45, .42);
            --panel-border: rgba(255, 255, 255, .14);
        }}

        html, body, [class*="css"] {{
            font-family: 'Inter', sans-serif;
        }}

        .stApp {{
            background:
                radial-gradient(circle at 80% 8%, {theme["glow"]} 0%, transparent 32%),
                linear-gradient(135deg, {theme["start"]} 0%, {theme["end"]} 100%);
            color: var(--text-main);
        }}

        [data-testid="stHeader"] {{
            background: transparent;
        }}

        [data-testid="stMainBlockContainer"] {{
            max-width: 1320px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }}

        h1, h2, h3, p, label {{
            font-family: 'Inter', sans-serif;
        }}

        .brand-row {{
            display: flex;
            align-items: center;
            gap: 13px;
            margin-bottom: 7px;
        }}

        .brand-icon {{
            width: 48px;
            height: 48px;
            display: flex;
            align-items: center;
            justify-content: center;
            border-radius: 15px;
            background: rgba(255,255,255,.15);
            border: 1px solid rgba(255,255,255,.2);
            font-size: 25px;
            box-shadow: 0 8px 24px rgba(0,0,0,.14);
        }}

        .stApp .brand-name {{
            color: #fff;
            font-size: 1.65rem;
            line-height: 1.2;
            font-weight: 800;
            letter-spacing: -.045em;
            margin: 0;
        }}

        .stApp .brand-tag {{
            color: rgba(255,255,255,.68);
            font-size: .72rem;
            font-weight: 700;
            letter-spacing: .14em;
            margin: 3px 0 0 1px;
            text-transform: uppercase;
        }}

        .hero-title {{
            color: #fff;
            font-size: clamp(2rem, 4vw, 3.25rem);
            line-height: 1.08;
            letter-spacing: -.055em;
            font-weight: 800;
            margin: 28px 0 10px 0;
        }}

        .hero-subtitle {{
            color: rgba(255,255,255,.76);
            font-size: 1.03rem;
            line-height: 1.65;
            max-width: 680px;
            margin-bottom: 24px;
        }}

        .stApp .section-label {{
            color: rgba(255,255,255,.82);
            font-size: .78rem;
            font-weight: 700;
            letter-spacing: .12em;
            text-transform: uppercase;
            margin: 0 0 12px 0;
        }}

        .glass-card {{
            background: var(--panel);
            border: 1px solid var(--panel-border);
            border-radius: 22px;
            padding: 22px;
            box-shadow: 0 18px 45px rgba(0,0,0,.13);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
        }}

        .upload-hint {{
            color: rgba(255,255,255,.68);
            font-size: .85rem;
            margin-top: 5px;
        }}

        [data-testid="stFileUploader"] {{
            margin-top: 10px;
        }}

        [data-testid="stFileUploaderDropzone"] {{
            background: rgba(255,255,255,.075) !important;
            border: 1.5px dashed rgba(255,255,255,.35) !important;
            border-radius: 17px !important;
            padding: 22px 14px !important;
        }}

        [data-testid="stFileUploaderDropzone"]:hover {{
            background: rgba(255,255,255,.12) !important;
            border-color: var(--accent) !important;
        }}

        [data-testid="stFileUploaderDropzone"] span,
        [data-testid="stFileUploaderDropzone"] small,
        [data-testid="stFileUploaderDropzone"] p,
        [data-testid="stFileUploaderDropzone"] div {{
            color: #fff;
        }}

        .stApp, .stApp div:not([data-testid="stIconMaterial"]) {{
            font-family: 'Inter', 'Segoe UI', sans-serif;
        }}

        [data-testid="stFileUploader"] button,
        [data-testid="stFileUploader"] [data-testid="stBaseButton-secondary"],
        [data-testid="stBaseButton-secondary"] {{
            background-color: #FFFFFF !important;
            color: #000000 !important;
            border: 1px solid rgba(0, 0, 0, 0.18) !important;
            border-radius: 10px !important;
            font-weight: 700 !important;
        }}

        [data-testid="stFileUploader"] button *,
        [data-testid="stFileUploader"] [data-testid="stBaseButton-secondary"] *,
        [data-testid="stBaseButton-secondary"] * {{
            color: #000000 !important;
        }}

        [data-testid="stFileChip"],
        [data-testid="stFileChip"] div,
        [data-testid="stFileUploader"] [data-testid="stFileChip"] button {{
            background: transparent !important;
            border: 0 !important;
        }}

        [data-testid="stFileUploader"] [data-testid="stFileChip"] *,
        [data-testid="stFileUploader"] [data-testid="stFileChip"] button * {{
            color: #FFFFFF !important;
        }}

        [data-testid="stFileUploader"] button[aria-label="Add files"] {{
            width: auto !important;
            padding: 0 14px !important;
        }}

        [data-testid="stFileUploader"] button[aria-label="Add files"]::after {{
            content: "Replace";
            margin-left: 6px;
            font-weight: 700;
            color: #000000;
        }}

        .result-card {{
            background: linear-gradient(145deg, rgba(255,255,255,.17), rgba(255,255,255,.07));
            border: 1px solid rgba(255,255,255,.22);
            border-radius: 22px;
            padding: 25px;
            box-shadow: 0 18px 45px rgba(0,0,0,.15);
            min-height: 230px;
        }}

        .result-kicker {{
            color: rgba(255,255,255,.7);
            font-size: .75rem;
            font-weight: 700;
            letter-spacing: .13em;
            text-transform: uppercase;
        }}

        .result-symbol {{
            font-size: 3.2rem;
            line-height: 1.25;
            margin: 17px 0 6px 0;
        }}

        .stApp .result-name {{
            color: #fff;
            font-size: clamp(1.8rem, 3vw, 2.5rem);
            font-weight: 800;
            letter-spacing: -.045em;
            margin: 0;
            overflow-wrap: anywhere;
        }}

        .result-description {{
            color: rgba(255,255,255,.78);
            font-size: .92rem;
            margin-top: 9px;
            line-height: 1.55;
        }}

        .category-tile {{
            text-align: center;
            padding: 15px 8px;
            border-radius: 16px;
            background: rgba(9, 25, 45, .23);
            border: 1px solid rgba(255,255,255,.11);
            color: rgba(255,255,255,.83);
            font-size: .82rem;
            font-weight: 600;
        }}

        .category-tile .emoji {{
            font-size: 1.6rem;
            margin-bottom: 7px;
        }}

        .category-tile.active {{
            background: rgba(255,255,255,.19);
            border: 1px solid var(--accent);
            color: #fff;
            box-shadow: 0 8px 22px rgba(0,0,0,.14);
        }}

        .footer-note {{
            color: rgba(255,255,255,.53);
            text-align: center;
            font-size: .76rem;
            padding-top: 28px;
        }}

        div[data-testid="stAlert"] {{
            border-radius: 14px;
        }}

        @media (max-width: 700px) {{
            [data-testid="stMainBlockContainer"] {{
                padding: 1.2rem 1rem 2rem 1rem;
            }}
            .glass-card {{
                padding: 17px;
            }}
        }}
        .photo {{ margin: 0; }}

        .photo img {{
            display: block;
            width: 100%;
            max-height: 520px;
            object-fit: contain;
            border-radius: 16px;
            background: rgba(9, 25, 45, .23);
        }}

        .photo figcaption {{
            color: rgba(255,255,255,.68);
            font-size: .85rem;
            margin-top: 8px;
            overflow-wrap: anywhere;
        }}

        .earlier img {{
            display: block;
            width: 100%;
            aspect-ratio: 4 / 3;
            object-fit: cover;
            border-radius: 14px;
        }}

        .earlier div {{
            color: #fff;
            font-weight: 700;
            margin-top: 8px;
        }}
        </style>
        """,
        target,
    )


def render_header():
    show_html(
        """
        <div class="brand-row">
            <div class="brand-icon">🌦️</div>
            <div>
                <p class="brand-name">WeatherVision AI</p>
                <p class="brand-tag">Intelligent Weather Recognition</p>
            </div>
        </div>
        <div class="hero-title">See the weather.<br>Understand the image.</div>
        <div class="hero-subtitle">
            Upload a photo and let the AI-powered image classifier identify
            the weather conditions captured in your image.
        </div>
        """
    )


def display_name(label):
    text = re.sub(r"[_\s]+", " ", str(label)).strip()
    return text[:1].upper() + text[1:]


def section_label(text):
    show_html(f'<p class="section-label" style="margin-top:20px;">{text}</p>')


def render_photo(source, name):
    show_html(
        f"""
        <figure class="photo">
            <img src="{source}" alt="Your photo">
            <figcaption>Image: {html.escape(name)}</figcaption>
        </figure>
        """
    )


def render_empty_preview():
    show_html(
        """
        <div style="min-height:260px;display:flex;flex-direction:column;align-items:center;
            justify-content:center;text-align:center;border:1px dashed rgba(255,255,255,.28);
            border-radius:16px;background:rgba(255,255,255,.045);padding:24px;">
            <div style="font-size:3.5rem;">🖼️</div>
            <div style="color:#fff;font-weight:700;font-size:1.05rem;margin-top:12px;">
                Your image preview will appear here
            </div>
            <div style="color:rgba(255,255,255,.62);font-size:.85rem;margin-top:6px;">
                Upload an image to get started
            </div>
        </div>
        """
    )


def render_result(label, theme):
    name = html.escape(display_name(label))
    section_label("AI classification result")
    result_column, detail_column = st.columns([1.05, 0.95], gap="large")

    with result_column:
        show_html(
            f"""
            <div class="result-card">
                <div class="result-kicker">AI prediction</div>
                <div class="result-symbol">{theme["symbol"]}</div>
                <p class="result-name">{name}</p>
                <div class="result-description">{theme["description"]}</div>
            </div>
            """
        )

    with detail_column:
        show_html(
            f"""
            <p class="section-label">Analysis summary</p>
            <div style="color:#fff;font-size:1.05rem;font-weight:700;margin:8px 0 12px 0;">
                Classification completed
            </div>
            <div style="color:rgba(255,255,255,.76);font-size:.9rem;line-height:1.7;">
                Your Orange model returned the category
                <strong style="color:{theme["accent"]};">{name}</strong>.
                The visual theme has been adapted to the predicted weather.
            </div>
            """
        )


def render_categories(model, predicted_label=None):
    """One tile for each class the model knows."""
    section_label("Weather categories")
    values = model.domain.class_var.values
    per_row = min(len(values), 6)
    for start in range(0, len(values), per_row):
        for column, value in zip(st.columns(per_row), values[start : start + per_row]):
            active = "active" if value == predicted_label else ""
            with column:
                show_html(
                    f"""
                    <div class="category-tile {active}">
                        <div class="emoji">{get_weather_theme(value)["symbol"]}</div>
                        {html.escape(display_name(value))}
                    </div>
                    """
                )


def remember(file_id, label, preview):
    history = st.session_state.setdefault("history", [])
    if not any(entry["id"] == file_id for entry in history):
        history.insert(0, {"id": file_id, "label": label, "preview": preview})
        del history[HISTORY_SHOWN + 1 :]


def render_history(current_id):
    entries = [e for e in st.session_state.get("history", []) if e["id"] != current_id]
    if not entries:
        return
    section_label("Earlier photos")
    for column, entry in zip(st.columns(HISTORY_SHOWN), entries):
        name = html.escape(display_name(entry["label"]))
        with column:
            show_html(
                f"""
                <div class="earlier">
                    <img src="{entry["preview"]}" alt="Earlier photo">
                    <div>{get_weather_theme(entry["label"])["symbol"]} {name}</div>
                </div>
                """
            )


# ------------------------------------------------------------
# MAIN APPLICATION
# ------------------------------------------------------------
def get_model():
    """Find a model on disk, or let the user upload one."""
    model = find_model()
    if model is not None:
        return model

    with st.expander("⚙️ Model setup", expanded=True):
        st.info(
            "No Orange model was found. Upload your .pkcls or .pkl model to continue. "
            "Only use a file you trust, because opening it can run code."
        )
        uploaded = st.file_uploader(
            "Upload Orange classification model", type=["pkcls", "pkl"], key="model_uploader"
        )
    if uploaded is None:
        return None
    if st.session_state.get("model_id") != uploaded.file_id:
        st.session_state["model"] = unpack_model(uploaded.getvalue())
        st.session_state["model_id"] = uploaded.file_id
    return st.session_state["model"]


def show_error(error):
    st.error(f"**{error.title}.** {error.fix}")
    if error.retry:
        st.button("Try again")  # Any click reruns the page.


def main():
    styles = st.empty()
    apply_styles(st.session_state.get("theme", WEATHER_THEMES["default"]), styles)
    render_header()

    try:
        model = get_model()
    except AppError as error:
        show_error(error)
        return
    if model is None:
        return

    upload_column, preview_column = st.columns([0.95, 1.05], gap="large")
    with upload_column:
        show_html(
            """
            <div style="color:#fff;font-size:1.2rem;font-weight:700;">Choose a weather photo</div>
            <div class="upload-hint">Drag and drop an image, or browse your device.</div>
            """
        )
        upload = st.file_uploader(
            "Upload image",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            label_visibility="collapsed",
            key="weather_image_uploader",
        )
        show_html('<div class="upload-hint">Supported formats: JPG, JPEG, PNG, WEBP, BMP</div>')

    theme, label, problem = WEATHER_THEMES["default"], None, None
    with preview_column:
        if upload is None:
            render_empty_preview()
        else:
            try:
                image_bytes = upload.getvalue()
                suffix, preview = read_photo(image_bytes)
                render_photo(preview, upload.name)
                with st.spinner("Analyzing your image with Orange. The first one takes longer..."):
                    label = predict_weather(image_bytes, suffix, model, choose_embedder(model))
                theme = get_weather_theme(label)
                remember(upload.file_id, label, preview)
            except AppError as error:
                problem = error

    st.session_state["theme"] = theme
    apply_styles(theme, styles)
    if problem:
        show_error(problem)
    if label is not None:
        render_result(label, theme)
    render_categories(model, label)
    render_history(upload.file_id if upload else None)
    show_html(
        """
        <div class="footer-note">
            WeatherVision AI · Image classification powered by your trained Orange model
        </div>
        """
    )


if __name__ == "__main__":
    main()
