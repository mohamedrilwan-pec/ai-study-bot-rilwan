import time
from datetime import datetime
from zoneinfo import ZoneInfo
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

IST = ZoneInfo("Asia/Kolkata")

# Free-tier models ordered by speed and reliability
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

RETRYABLE_ERRORS = (
    "429",
    "RESOURCE_EXHAUSTED",
    "503",
    "UNAVAILABLE",
    "NOT_FOUND",
)


def now_ist() -> datetime:
    return datetime.now(IST)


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


def generate_with_fallback(
    contents,
    persona_name: str,
    primary_model: str,
    use_search: bool,
    use_code: bool,
):
    """Tries the selected free model first, then falls back on 429, 503, or NOT_FOUND."""
    current_dt = now_ist().strftime("%A, %B %d, %Y at %I:%M %p IST")
    tools = []
    if use_search:
        tools.append(types.Tool(google_search=types.GoogleSearch()))
    if use_code:
        tools.append(types.Tool(code_execution=types.ToolCodeExecution()))

    config = types.GenerateContentConfig(
        system_instruction=(
            f"{PERSONAS[persona_name]} "
            f"Current local date and time in India: {current_dt}."
        ),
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
            if any(token in err_str for token in RETRYABLE_ERRORS):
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
    current_ist = now_ist()
    st.write(f"**Date:** {current_ist.strftime('%d %b %Y')}")
    st.write(f"**Time (IST):** {current_ist.strftime('%I:%M %p')}")

    model_choice = st.selectbox(
        "Primary Free Model",
        FREE_MODELS,
        index=0,
        help="Auto-switches to another free model if one hits a rate limit or is busy.",
    )
    persona_choice = st.selectbox("Mode", list(PERSONAS.keys()), index=0)

    st.divider()
    st.subheader("Tools (Free Tier)")
    enable_search = st.toggle(
        "Live Google Search",
        value=False,
        help="Turn ON for today's news/weather. Keep OFF for normal chat to save search quota.",
    )
    enable_code = st.toggle("Python Math & Code Runner", value=True)
    st.caption("Tip: Start any message with `/search` to run a one-time live web search.")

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
    with col2:
        chat_export = "\n\n".join(
            f"**{m['role'].upper()}:**\n{m['content']}" for m in st.session_state.messages
        )
        st.download_button(
            "Export Chat",
            data=chat_export or "No messages yet.",
            file_name=f"chat_{current_ist.strftime('%Y%m%d_%H%M')}.md",
            mime="text/markdown",
            use_container_width=True,
        )

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("file_name"):
            st.caption(f"📎 Attached: `{msg['file_name']}`")
        st.markdown(msg["content"])
        if msg.get("model_used"):
            st.caption(f"Model: `{msg['model_used']}`")
        if msg.get("sources"):
            with st.expander("Web Sources"):
                for title, uri in msg["sources"]:
                    st.markdown(f"- [{title}]({uri})")

# Handle new prompt
if prompt := st.chat_input("Ask anything (or type /search for live news & weather)..."):
    use_search_now = enable_search or prompt.strip().lower().startswith("/search")
    clean_prompt = (
        prompt.replace("/search", "", 1).strip()
        if prompt.strip().lower().startswith("/search")
        else prompt
    )
    file_label = uploaded_file.name if uploaded_file is not None else None

    with st.chat_message("user"):
        if file_label:
            st.caption(f"📎 Attached: `{file_label}`")
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                file_part = None
                if uploaded_file is not None:
                    file_part = types.Part.from_bytes(
                        data=uploaded_file.getvalue(),
                        mime_type=uploaded_file.type or "application/octet-stream",
                    )

                contents = build_contents(
                    st.session_state.messages, clean_prompt, file_part
                )
                response, used_model = generate_with_fallback(
                    contents=contents,
                    persona_name=persona_choice,
                    primary_model=model_choice,
                    use_search=use_search_now,
                    use_code=enable_code,
                )

                reply_text = response.text or "No response text returned."

                sources = []
                candidate = response.candidates[0] if response.candidates else None
                if candidate and candidate.grounding_metadata:
                    chunks = candidate.grounding_metadata.grounding_chunks or []
                    for chunk in chunks:
                        if chunk.web and chunk.web.uri:
                            title = chunk.web.title or chunk.web.uri
                            sources.append((title, chunk.web.uri))

                st.markdown(reply_text)
                st.caption(f"Model: `{used_model}`")
                if sources:
                    with st.expander("Web Sources"):
                        for title, uri in sources:
                            st.markdown(f"- [{title}]({uri})")

                st.session_state.messages.append(
                    {"role": "user", "content": prompt, "file_name": file_label}
                )
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": reply_text,
                        "model_used": used_model,
                        "sources": sources,
                    }
                )
            except Exception as e:
                err_msg = str(e)
                if any(token in err_msg for token in RETRYABLE_ERRORS):
                    st.warning(
                        "Free-tier models are temporarily busy or at their quota limit. "
                        "Wait 30–60 seconds and try again (or turn OFF Live Google Search if it is on)."
                    )
                else:
                    st.error(f"Error: {e}")
