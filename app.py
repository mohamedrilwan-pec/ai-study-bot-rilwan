from datetime import datetime
import streamlit as st
from google import genai
from google.genai import types

# Page setup
st.set_page_config(page_title="Daily AI Assistant", page_icon="🤖", layout="centered")
st.title("🤖 Daily AI Assistant")
st.caption("Live Google Search • File & Document Q&A • Python Math & Code Execution")

# Verify API key in Streamlit Secrets
if "GEMINI_API_KEY" not in st.secrets:
    st.error("Missing GEMINI_API_KEY in Streamlit Secrets. Add it in Settings > Secrets.")
    st.stop()

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

# Assistant persona presets
PERSONAS = {
    "General Daily Assistant": (
        "You are a sharp, helpful personal AI assistant. Give clear, accurate, "
        "well-structured answers. Use Google Search for current events, today's news, "
        "weather, scores, or live facts, and use Python code execution for exact math."
    ),
    "Study & Exam Tutor": (
        "You are a patient, step-by-step study tutor. Break down concepts clearly, "
        "verify calculations with code execution, and end with a quick check-in question."
    ),
    "Coding & Debugging Helper": (
        "You are an expert software engineer. Provide clean, working code, explain "
        "root causes concisely, and verify logic before answering."
    ),
    "Summarizer & Writer": (
        "You are a crisp editor and writer. Summarize documents clearly using bullet "
        "points and draft natural, polished text tailored to the user's goal."
    ),
}


def create_chat(persona_name: str, model_name: str, use_search: bool, use_code: bool):
    today = datetime.now().strftime("%A, %B %d, %Y")
    tools = []
    if use_search:
        tools.append(types.Tool(google_search=types.GoogleSearch()))
    if use_code:
        tools.append(types.Tool(code_execution=types.ToolCodeExecution()))

    return client.chats.create(
        model=model_name,
        config=types.GenerateContentConfig(
            system_instruction=(
                f"{PERSONAS[persona_name]} "
                f"Today's date is {today}."
            ),
            tools=tools if tools else None,
            temperature=0.7,
        ),
    )


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar controls
with st.sidebar:
    st.header("Assistant Settings")
    st.write(f"*Date:* {datetime.now().strftime('%d %b %Y')}")

    model_choice = st.selectbox(
        "Model",
        ["gemini-3.5-flash-lite", "gemini-2.5-flash"],
        index=0,
        help="gemini-3.5-flash-lite is fastest with high free-tier limits.",
    )
    persona_choice = st.selectbox("Mode", list(PERSONAS.keys()), index=0)
    enable_search = st.toggle("Live Google Search", value=True)
    enable_code = st.toggle("Python Math & Code Runner", value=True)

    st.divider()
    st.subheader("Attach a File (Optional)")
    uploaded_file = st.file_uploader(
        "Upload PDF, image, audio, or text/code to ask about it",
        type=["pdf", "png", "jpg", "jpeg", "webp", "txt", "py", "csv", "md", "mp3", "wav"],
    )

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        if st.button("New Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pop("chat", None)
            st.session_state.pop("chat_config", None)
            st.rerun()
    with col2:
        chat_export = "\n\n".join(
            f"*{m['role'].upper()}:*\n{m['content']}" for m in st.session_state.messages
        )
        st.download_button(
            "Export Chat",
            data=chat_export or "No messages yet.",
            file_name=f"chat_{datetime.now().strftime('%Y%m%d_%H%M')}.md",
            mime="text/markdown",
            use_container_width=True,
        )

# Recreate chat session if settings changed or chat doesn't exist yet
current_config = (persona_choice, model_choice, enable_search, enable_code)
if "chat" not in st.session_state or st.session_state.get("chat_config") != current_config:
    st.session_state.chat = create_chat(*current_config)
    st.session_state.chat_config = current_config

# Render existing conversation
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("file_name"):
            st.caption(f"📎 Attached: {msg['file_name']}")
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Web Sources"):
                for title, uri in msg["sources"]:
                    st.markdown(f"- [{title}]({uri})")

# Handle new user prompt
if prompt := st.chat_input("Ask anything (today's news, study help, math, coding, or uploaded file)..."):
    file_label = uploaded_file.name if uploaded_file is not None else None

    st.session_state.messages.append(
        {"role": "user", "content": prompt, "file_name": file_label}
    )
    with st.chat_message("user"):
        if file_label:
            st.caption(f"📎 Attached: {file_label}")
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                if uploaded_file is not None:
                    file_bytes = uploaded_file.getvalue()
                    mime_type = uploaded_file.type or "application/octet-stream"
                    message_payload = [
                        types.Part.from_bytes(data=file_bytes, mime_type=mime_type),
                        prompt,
                    ]
                else:
                    message_payload = prompt

                response = st.session_state.chat.send_message(message_payload)
                reply_text = response.text or "No text response returned."

                # Extract Google Search grounding sources if available
                sources = []
                candidate = response.candidates[0] if response.candidates else None
                if candidate and candidate.grounding_metadata:
                    chunks = candidate.grounding_metadata.grounding_chunks or []
                    for chunk in chunks:
                        if chunk.web and chunk.web.uri:
                            title = chunk.web.title or chunk.web.uri
                            sources.append((title, chunk.web.uri))

                st.markdown(reply_text)
                if sources:
                    with st.expander("Web Sources"):
                        for title, uri in sources:
                            st.markdown(f"- [{title}]({uri})")

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": reply_text,
                        "sources": sources,
                    }
                )
            except Exception as e:
                st.error(f"Error: {e}")
