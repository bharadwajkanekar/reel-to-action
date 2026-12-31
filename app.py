import os
import time
import tempfile
import urllib.parse
from datetime import date, timedelta
from typing import List, Literal

import requests
import streamlit as st
import yt_dlp
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()


# --- HELPER TO READ SECRETS (WORKS BOTH LOCALLY & ON STREAMLIT CLOUD) ---
def get_secret(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.getenv(key, default)


GEMINI_API_KEY = get_secret("GEMINI_API_KEY")
DEFAULT_APPS_SCRIPT_URL = get_secret("APPS_SCRIPT_URL")
AMAZON_DOMAIN = get_secret("AMAZON_DOMAIN", "amazon.in")
AFFILIATE_TAG = get_secret("AMAZON_AFFILIATE_TAG", "yourtag-21")
MODEL_NAME = "gemini-3.8-flash"

client = genai.Client(api_key=GEMINI_API_KEY)


# --- 1. STRUCTURED OUTPUT SCHEMA ---
class HabitItem(BaseModel):
    habit_name: str
    frequency: Literal["Daily", "Weekly"]
    how_to_trigger: str = Field(description="Concrete cue or instruction to perform the habit")


class ActionItem(BaseModel):
    task_name: str
    priority: Literal["High", "Medium", "Low"]
    details: str


class ProductRecommendation(BaseModel):
    product_name: str = Field(description="Clean product or book title")
    product_type: str = Field(description="e.g., Book, Fitness Gear, Gadget, Supplement")
    search_query: str = Field(description="Optimized Amazon search query including author/brand if mentioned")
    why_mentioned: str


class VideoAnalysis(BaseModel):
    main_category: Literal["Health", "Wealth", "Learning", "Personality & Habits", "Entertainment", "Other"]
    subcategory: str = Field(description="Concise 2nd-layer label, e.g. 'AI Certifications', 'Books', 'Mobility'")
    summary_and_steps: str = Field(description="Clear numbered instructions, steps, or core message from audio + on-screen text")
    fact_check_verdict: Literal["Verified", "Partially True", "Misleading / Hype", "Opinion / Subjective"]
    fact_check_note: str = Field(description="1-line validation reason")
    credibility_score: int = Field(ge=1, le=10)
    actionability_score: int = Field(ge=1, le=10)
    goal_alignment_score: int = Field(ge=1, le=10)
    effort_to_impact_score: int = Field(ge=1, le=10)
    worth_watching: bool
    habits: List[HabitItem] = Field(default_factory=list, description="Recurring behaviors to build")
    one_time_tasks: List[ActionItem] = Field(default_factory=list, description="One-off tasks like checking a cert or trying a tool")
    products: List[ProductRecommendation] = Field(default_factory=list, description="Any books, gear, or products recommended")


# --- 2. CORE FUNCTIONS ---
def build_affiliate_link(search_query: str) -> str:
    encoded = urllib.parse.quote_plus(search_query)
    return f"https://www.{AMAZON_DOMAIN}/s?k={encoded}&tag={AFFILIATE_TAG}"


def is_youtube_url(url: str) -> bool:
    return any(domain in url.lower() for domain in ["youtube.com", "youtu.be"])


def normalize_youtube_url(url: str) -> str:
    """Converts Shorts/youtu.be links and strips ?si=... tracking params into a clean watch URL."""
    parsed = urllib.parse.urlparse(url)
    path = parsed.path

    if "/shorts/" in path:
        video_id = path.split("/shorts/")[1].split("/")[0]
        return f"https://www.youtube.com/watch?v={video_id}"
    if "youtu.be" in parsed.netloc:
        video_id = path.strip("/").split("/")[0]
        return f"https://www.youtube.com/watch?v={video_id}"

    qs = urllib.parse.parse_qs(parsed.query)
    if "v" in qs:
        return f"https://www.youtube.com/watch?v={qs['v'][0]}"
    return url


def clean_instagram_url(url: str) -> str:
    if "instagram.com" in url:
        url = url.split("?")[0]
    return url


def build_prompt(caption: str, user_profile: str) -> str:
    return f"""
    You are a strict personal knowledge filter. Watch this video carefully—read ALL on-screen text,
    menus, book covers, URLs, and listen to the audio. Ignore filler and background music.

    Video Caption / Description:
    {caption or "Not provided"}

    User's Personal Goals & Filter Profile:
    {user_profile}

    Tasks:
    1. Categorize into Main Category + Subcategory (2 layers).
    2. Extract the exact instructions, steps, or suggestions (include exact names, URLs, book titles).
    3. Critically validate the claims (flag hype, clickbait, or outdated advice).
    4. Score 1-10 on Credibility, Actionability, Goal Alignment (against the user profile), and Effort-to-Impact.
    5. Split actionable takeaways into recurring 'habits' vs 'one_time_tasks'.
    6. Extract any physical/digital products mentioned (books, resistance bands, tools, etc.) for shopping links.
    """


def download_video_and_caption(url: str, temp_dir: str):
    url = clean_instagram_url(url)
    ydl_opts = {
        "outtmpl": os.path.join(temp_dir, "video.%(ext)s"),
        "format": "mp4/best[ext=mp4]/best",
        "quiet": True,
        "no_warnings": True,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            filepath = ydl.prepare_filename(info)
            caption = info.get("description") or info.get("title") or ""
            return filepath, caption[:1500]
    except Exception:
        if "instagram.com/reel/" in url:
            fallback_url = url.replace("/reel/", "/p/")
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(fallback_url, download=True)
                filepath = ydl.prepare_filename(info)
                caption = info.get("description") or info.get("title") or ""
                return filepath, caption[:1500]
        raise


def analyze_youtube_url(url: str, user_profile: str) -> VideoAnalysis:
    clean_url = normalize_youtube_url(url)
    video_part = types.Part.from_uri(file_uri=clean_url, mime_type="video/mp4")
    prompt = build_prompt("", user_profile)

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[video_part, prompt],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=VideoAnalysis,
            temperature=0.2,
        ),
    )
    return VideoAnalysis.model_validate_json(response.text)


def analyze_video_file(filepath: str, caption: str, user_profile: str) -> VideoAnalysis:
    video_file = client.files.upload(file=filepath)

    while video_file.state.name == "PROCESSING":
        time.sleep(2)
        video_file = client.files.get(name=video_file.name)

    if video_file.state.name == "FAILED":
        raise RuntimeError("Gemini video processing failed.")

    prompt = build_prompt(caption, user_profile)

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[video_file, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=VideoAnalysis,
                temperature=0.2,
            ),
        )
        return VideoAnalysis.model_validate_json(response.text)
    finally:
        client.files.delete(name=video_file.name)


def save_to_google_sheet(url: str, data: VideoAnalysis, script_url: str):
    if not script_url:
        raise ValueError("Paste your Google Apps Script Web App URL in the left sidebar first.")

    today = date.today()
    avg_score = round(
        (data.credibility_score + data.actionability_score + data.goal_alignment_score + data.effort_to_impact_score) / 4,
        1,
    )
    deadline_days = {"High": 3, "Medium": 7, "Low": 14}

    payload = {
        "vault_row": [
            today.isoformat(),
            url,
            data.main_category,
            data.subcategory,
            data.summary_and_steps,
            f"{data.fact_check_verdict}: {data.fact_check_note}",
            avg_score,
            "Yes" if data.worth_watching else "No",
        ],
        "habit_rows": [
            [h.habit_name, h.frequency, h.how_to_trigger, data.main_category, "Backlog", url]
            for h in data.habits
        ],
        "action_rows": [
            [
                t.task_name,
                t.details,
                data.main_category,
                t.priority,
                (today + timedelta(days=deadline_days[t.priority])).isoformat(),
                "To Do",
                url,
            ]
            for t in data.one_time_tasks
        ],
        "product_rows": [
            [
                today.isoformat(),
                p.product_name,
                p.product_type,
                p.why_mentioned,
                f'=HYPERLINK("{build_affiliate_link(p.search_query)}", "Buy {p.product_name}")',
                url,
            ]
            for p in data.products
        ],
    }

    resp = requests.post(script_url, json=payload, timeout=20)
    resp.raise_for_status()


# --- 3. STREAMLIT UI ---
st.set_page_config(page_title="Reel-to-Action Vault", layout="wide")

with st.sidebar:
    st.header("Your Settings")
    user_script_url = st.text_input(
        "Google Sheet Web App URL (Optional)",
        value=DEFAULT_APPS_SCRIPT_URL,
        placeholder="https://script.google.com/macros/s/.../exec",
        help="Paste your Apps Script URL to auto-save results to your own Google Sheet.",
    )
    user_profile = st.text_area(
        "Your Goals & Filter Profile",
        value="- Focus areas: AI & automation, practical non-fiction books, fitness & daily habits.\n- Prefer concrete steps backed by evidence.\n- Penalize clickbait and motivational fluff.",
        height=140,
    )

st.title("Reel-to-Action Vault")
st.caption("Paste Instagram Reels, Facebook Reels, or YouTube Shorts (one per line).")

links_input = st.text_area(
    "Video Links",
    height=120,
    placeholder="https://www.instagram.com/reel/...\nhttps://youtube.com/shorts/...",
)
save_to_sheet = st.checkbox("Auto-save results to my Google Sheet", value=bool(user_script_url))

if st.button("Process Videos", type="primary"):
    urls = [u.strip() for u in links_input.splitlines() if u.strip()]
    if not urls:
        st.warning("Paste at least one link first.")
    elif not GEMINI_API_KEY:
        st.error("Gemini API Key is missing. Add it in Streamlit Secrets.")
    else:
        for url in urls:
            with st.status(f"Processing: {url}", expanded=True) as status:
                try:
                    if is_youtube_url(url):
                        st.write("Sending YouTube video directly to Gemini...")
                        result = analyze_youtube_url(url, user_profile)
                    else:
                        with tempfile.TemporaryDirectory() as tmp:
                            st.write("Downloading video & caption...")
                            filepath, caption = download_video_and_caption(url, tmp)

                            st.write("Analyzing frames, audio & validating claims...")
                            result = analyze_video_file(filepath, caption, user_profile)

                    if save_to_sheet:
                        st.write("Sending to your Google Sheet...")
                        save_to_google_sheet(url, result, user_script_url)

                    status.update(label=f"Done: {result.main_category} > {result.subcategory}", state="complete")

                    avg = round(
                        (result.credibility_score + result.actionability_score + result.goal_alignment_score + result.effort_to_impact_score) / 4,
                        1,
                    )
                    col1, col2 = st.columns([2, 1])
                    with col1:
                        st.subheader(f"{result.main_category} → {result.subcategory}")
                        st.markdown(f"**Fact-Check:** `{result.fact_check_verdict}` — {result.fact_check_note}")
                        st.markdown(result.summary_and_steps)
                    with col2:
                        st.metric("Overall Score", f"{avg} / 10")
                        st.write(
                            f"Credibility: **{result.credibility_score}** | "
                            f"Actionability: **{result.actionability_score}** | "
                            f"Alignment: **{result.goal_alignment_score}** | "
                            f"Impact: **{result.effort_to_impact_score}**"
                        )

                    if result.products:
                        st.markdown("#### Recommended Products")
                        p_cols = st.columns(min(len(result.products), 3))
                        for idx, prod in enumerate(result.products):
                            with p_cols[idx % 3]:
                                st.info(f"**{prod.product_name}** ({prod.product_type})\n\n{prod.why_mentioned}")
                                st.link_button(f"Buy {prod.product_name}", build_affiliate_link(prod.search_query))

                    st.divider()
                except Exception as e:
                    status.update(label=f"Failed: {url}", state="error")
                    st.error(str(e))

st.caption("Disclosure: Product links may earn an affiliate commission at no extra cost to you.")
