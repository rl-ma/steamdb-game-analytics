"""Streamlit frontend: a form that sends one game to the API and shows the prediction."""

import os
from datetime import date

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://api:8000").rstrip("/")

GENRES = [
    "Action",
    "Adventure",
    "Casual",
    "Indie",
    "RPG",
    "Simulation",
    "Strategy",
    "Sports",
    "Racing",
    "Massively Multiplayer",
    "Free To Play",
    "Early Access",
]

CATEGORIES = [
    "Single-player",
    "Multi-player",
    "PvP",
    "Co-op",
    "Online Co-op",
    "Steam Achievements",
    "Steam Cloud",
    "Steam Trading Cards",
    "Steam Workshop",
    "Includes level editor",
    "Full controller support",
]


def check_api():
    """Ask the API's /health endpoint if it is up. Returns (is_up, model_ready)."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        response.raise_for_status()
        return True, bool(response.json().get("model_ready"))
    except (requests.RequestException, ValueError):
        return False, False


def send_prediction(game):
    """POST one game to /predict. Shows a friendly message and returns None on failure."""
    try:
        response = requests.post(f"{API_URL}/predict", json=game, timeout=30)
    except requests.ConnectionError:
        st.error(
            "The prediction service is not reachable. "
            "Check that the API container is running (`docker compose ps`), then try again."
        )
        return None
    except requests.Timeout:
        st.error("The prediction service took too long to answer. Please try again.")
        return None

    if response.status_code == 422:
        st.error("The API rejected some of the values. Check the form and try again.")
        with st.expander("Details from the API"):
            st.json(response.json())
        return None
    if not response.ok:
        st.error(f"The API returned an error (HTTP {response.status_code}). Please try again.")
        return None

    try:
        return response.json()
    except ValueError:
        st.error("The API sent back something unreadable. Please try again.")
        return None


def show_result(result):
    """Turn the API response into a readable answer."""
    if not result.get("model_ready", True):
        st.warning(
            "The trained model is not loaded yet, so there is no real prediction. "
            "Wait for training to finish and try again."
        )
        return

    probability = float(result["probability"])
    percent = round(probability * 100)

    if result.get("prediction"):
        st.success(f"Likely to keep its players: {percent}%")
    else:
        st.info(f"Unlikely to keep its players: {percent}% chance")

    st.progress(min(max(probability, 0.0), 1.0))

    caption = (
        "The percentage is the model's estimated chance that this game keeps more players "
        "than expected for its size and age."
    )
    version = result.get("model_version")
    if version:
        caption += f" Model version: {version}."
    st.caption(caption)


st.set_page_config(page_title="Steam staying power", page_icon="🎮")

st.title("Will this game keep its players?")
st.write(
    "Describe a game as it looks at launch. The model estimates whether it will still have "
    "more players than expected for its size years later."
)

api_up, model_ready = check_api()
if not api_up:
    st.warning(
        "The prediction service is not responding right now. You can still fill in the form."
    )
elif not model_ready:
    st.warning("The service is up, but the trained model is still loading.")

with st.form("game_form"):
    name = st.text_input("Game name", value="My Test Game")
    release_date = st.date_input(
        "Release date",
        value=date(2023, 6, 15),
        min_value=date(2000, 1, 1),
        max_value=date(2030, 12, 31),
    )

    col1, col2 = st.columns(2)
    with col1:
        regular_price = st.number_input("Regular price (USD)", min_value=0.0, value=19.99, step=1.0)
        required_age = st.number_input("Required age", min_value=0, max_value=21, value=0)
        achievements = st.number_input("Number of achievements", min_value=0, value=30)
    with col2:
        n_languages = st.number_input("Languages supported", min_value=0, value=5)
        n_audio_languages = st.number_input("Languages with audio", min_value=0, value=1)
        n_screenshots = st.number_input("Store screenshots", min_value=0, value=8)

    mac = st.checkbox("Runs on Mac")
    linux = st.checkbox("Runs on Linux")
    has_content_notes = st.checkbox("Store page has content notes")

    genres = st.multiselect("Genres", GENRES, default=["Strategy", "Indie"])
    categories = st.multiselect(
        "Store features", CATEGORIES, default=["Single-player", "Steam Achievements"]
    )

    submitted = st.form_submit_button("Predict staying power")

if submitted:
    game = {
        "name": name,
        "release_date": release_date.isoformat(),
        "regular_price": float(regular_price),
        "required_age": int(required_age),
        "achievements": int(achievements),
        "n_languages": int(n_languages),
        "n_audio_languages": int(n_audio_languages),
        "n_screenshots": int(n_screenshots),
        "mac": mac,
        "linux": linux,
        "has_content_notes": has_content_notes,
        "genres": ",".join(genres),
        "categories": ",".join(categories),
    }
    with st.spinner("Asking the model..."):
        result = send_prediction(game)
    if result is not None:
        show_result(result)
