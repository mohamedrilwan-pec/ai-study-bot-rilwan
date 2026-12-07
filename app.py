import streamlit as st
from google import genai
from google.genai import types

# Page config
st.set_page_config(page_title="Your AI Study Buddy", page_icon="📚")
st.title("Your AI Study Buddy")

# Initialize the Gemini Client using Streamlit secrets
try:
    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
except Exception as e:
    st.error(
        "Could not initialize Gemini Client. Please check that GEMINI_API_KEY is set in Streamlit Secrets."
    )
    st.stop()

# Define the persona
system_instruction = (
    "You are a helpful study buddy. Answer questions clearly and concisely."
)

# Maintain chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("Ask a study question..."):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate and display assistant response
    with st.chat_message("assistant"):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                ),
            )
            response_text = response.text
            st.markdown(response_text)
            st.session_state.messages.append(
                {"role": "assistant", "content": response_text}
            )
        except Exception as e:
            st.error(f"An error occurred while generating the response: {e}")
