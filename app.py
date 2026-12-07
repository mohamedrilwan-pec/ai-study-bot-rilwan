import streamlit as st
from google import genai
from google.genai import types

# Set up the page
st.set_page_config(page_title="Study Buddy")
st.title("Your AI Study Buddy")

# Initialize the Gemini client
# Replace with your actual API key
client = genai.Client(apiKey="YOUR_API_KEY")

system_instruction = "You are a helpful study buddy. Answer only study-related questions clearly and accurately. If asked about anything else, politely decline."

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
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction
            )
        )
        st.markdown(response.text)
    st.session_state.messages.append({"role": "assistant", "content": response.text})
