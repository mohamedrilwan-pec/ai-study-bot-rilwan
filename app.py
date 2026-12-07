from datetime import datetime
import streamlit as st
from google import genai
from google.genai import types

# Page configuration
st.set_page_config(page_title="Daily AI Assistant", page_icon="🤖")
st.title("🤖 Daily AI Assistant")
st.caption("Live daily updates with Google Search + AI Image Generation")

# Check API key in Streamlit Secrets
if "GEMINI_API_KEY" not in st.secrets:
    st.error("Missing GEMINI_API_KEY in Streamlit Secrets!")
    st.stop()

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


# Create chat session with live date & Google Search grounding
def create_chat():
    today = datetime.now().strftime("%A, %B %d, %Y")
    return client.chats.create(
        model="gemini-2.5-flash-image",
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are a helpful, smart personal AI assistant. "
                f"Today's date is {today}. "
                "Use Google Search whenever the user asks about current events, "
                "today's news, weather, sports scores, or up-to-date facts. "
                "Keep your answers clear, accurate, and easy to read."
            ),
            tools=[types.Tool(google_search=types.GoogleSearch())],
            temperature=1.0,
        ),
    )


# Helper function to detect if user wants an image generated
def is_image_request(text: str) -> bool:
    triggers = (
        "generate an image",
        "generate image",
        "create an image",
        "create image",
        "draw ",
        "make a picture",
        "make an image",
        "generate a picture",
        "image of ",
        "picture of ",
    )
    lower_text = text.lower().strip()
    return lower_text.startswith("/image") or any(t in lower_text for t in triggers)


# Helper function to generate an image using Gemini native image model
def generate_image(prompt: str) -> bytes | None:
    clean_prompt = prompt.replace("/image", "", 1).strip()
    response = client.models.generate_content(
        model="gemini-2.5-flash-image",
        contents=clean_prompt,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
        ),
    )
    for part in response.parts or []:
        if part.inline_data and part.inline_data.data:
            return part.inline_data.data
    return None


# Initialize session state
if "chat" not in st.session_state:
    st.session_state.chat = create_chat()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar controls
with st.sidebar:
    st.header("Assistant Controls")
    st.write(f"*Current Date:* {datetime.now().strftime('%d %b %Y')}")
    mode = st.radio(
        "Mode",
        ["Auto (Chat + Image)", "Chat & Live Search", "Generate Image"],
        index=0,
    )
    st.caption("Tip: Type 'generate an image of...' or start with /image anytime.")
    if st.button("Clear Conversation"):
        st.session_state.chat = create_chat()
        st.session_state.messages = []
        st.rerun()

# Display chat history (text, images, and sources)
for idx, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        if message.get("content"):
            st.markdown(message["content"])
        if message.get("image"):
            st.image(message["image"], use_container_width=True)
            st.download_button(
                label="Download Image",
                data=message["image"],
                file_name=f"assistant_image_{idx}.png",
                mime="image/png",
                key=f"dl_{idx}",
            )
        if message.get("sources"):
            with st.expander("Sources"):
                for title, uri in message["sources"]:
                    st.markdown(f"- [{title}]({uri})")

# React to user input
if prompt := st.chat_input("Ask anything or say 'generate an image of...'"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    want_image = (mode == "Generate Image") or (
        mode == "Auto (Chat + Image)" and is_image_request(prompt)
    )

    with st.chat_message("assistant"):
        if want_image:
            with st.spinner("Creating your image..."):
                try:
                    img_bytes = generate_image(prompt)
                    if img_bytes:
                        caption = "Here is your generated image:"
                        st.markdown(caption)
                        st.image(img_bytes, use_container_width=True)
                        msg_idx = len(st.session_state.messages)
                        st.download_button(
                            label="Download Image",
                            data=img_bytes,
                            file_name=f"assistant_image_{msg_idx}.png",
                            mime="image/png",
                            key=f"dl_{msg_idx}",
                        )
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": caption,
                                "image": img_bytes,
                            }
                        )
                    else:
                        st.warning("No image was returned. Try describing the image differently.")
                except Exception as e:
                    st.error(f"Image generation error: {e}")
        else:
            with st.spinner("Thinking & checking latest info..."):
                try:
                    response = st.session_state.chat.send_message(prompt)
                    reply_text = response.text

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
                        with st.expander("Sources"):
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
