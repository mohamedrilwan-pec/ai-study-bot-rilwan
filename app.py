import time
from datetime import datetime
import streamlit as st
from google import genai
from google.genai import types

# Page setup
st.set_page_config(page_title="Daily AI Assistant", page_icon="🤖", layout="centered")
st.title("🤖 Daily AI Assistant")
st.caption("100% Free-Tier Ready • Auto-Fallback • Live Search & File Q&A")

# Verify API key in Streamlit Secrets
if "GEMINI_API_KEY" not in st.secrets:
    st.error("Missing GEMINI_API_KEY in Streamlit Secrets. Add it in Settings > Secrets.")
    st.stop()

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

# Free-tier models ordered by highest RPM / reliability
FREE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]

PERSONAS = {
    "General Daily Assistant": (
        "You are a sharp, helpful personal AI assistant. Give clear, accurate, "
        "well-structured answers. When Google Search is active, use it for live news, "
        "weather, scores, or current facts."
    ),
    "Study & Exam Tutor": (
        "You are a patient, step-by-step study tutor. Break down concepts clearly, "
        "show worked steps for math or science, and end with a quick check-in question."
    ),
    "Coding & Debugging Helper": (
        "You are an expert software engineer. Provide clean, working code and explain "
        "the root cause concisely."
    ),
    "Summarizer & Writer": (
        "You are a crisp editor and writer. Summarize documents clearly using bullet "
        "points and draft natural, polished text."
    ),
}


def build_contents(history: list, current_prompt: str, file_part=None):
    """Builds conversation history using only the last 8 messages to save free-tier tokens."""
    contents = []
    for msg in history[-8:]:
        role = "user" if msg["role"] == "user" else "model"
        contents.append(
            types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])])
        )

    user_parts = []
    if file_part is not None:
        user_parts.append(file_part)
    user_parts.append(types.Part.from_text(text=current_prompt))
    contents.append(types.Content(role="user", parts=user_parts))
    return contents


def generate_with_fallback(contents, persona_name: str, primary_model: str, use_search: bool, use_code: bool):
    """Tries the selected free model first, then automatically falls back to other free models on 429."""
    today = datetime.now().strftime("%A, %B %d, %Y")
    tools = []
    if use_search:
        tools.append(types.Tool(google_search=types.GoogleSearch()))
    if use_code:
        tools.append(types.Tool(code_execution=types.ToolCodeExecution()))

    config = types.GenerateContentConfig(
        system_instruction=f"{PERSONAS[persona_name]} Today's date is {today}.",
        tools=tools if tools else None,
        temperature=0.7,
    )

    models_to_try = [primary_model] + [m for m in FREE_MODELS if m != primary_model]
    last_error = None

    for idx, model_name in enumerate(models_to_try):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
            return response, model_name
        except Exception as e:
            last_error = e
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "NOT_FOUND" in err_str:
                if idx < len(models_to_try) - 1:
                    time.sleep(1.5)
                    continue
            raise e

    raise last_error


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar controls
with st.sidebar:
    st.header("Assistant Settings")
    st.write(f"*Date:* {datetime.now().strftime('%d %b %Y')}")

    model_choice = st.selectbox(
        "Primary Free Model",
        FREE_MODELS,
        index=0,
        help="Auto-switches to another free model if one hits a rate limit.",
    )
    persona_choice = st.selectbox("Mode", list(PERSONAS.keys()), index=0)

    st.divider()
    st.subheader("Tools (Free Tier)")
    enable_search = st.toggle(
        "Live Google Search",
        value=False,
        help="Turn ON for today's news/weather. Keep OFF for normal chat to save daily search quota.",
    )
    enable_code = st.toggle("Python Math & Code Runner", value=True)
    st.caption("Tip: Start any message with /search to run a one-time live web search.")

    st.divider()
    st.subheader("Attach a File (Optional)")
    uploaded_file = st.file_uploader(
        "Upload PDF, image, audio, or text/code",
        type=["pdf", "png", "jpg", "jpeg", "webp", "txt", "py", "csv", "md", "mp3", "wav"],
    )

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        if st.button("New Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
