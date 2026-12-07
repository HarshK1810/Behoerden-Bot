import os

import requests                #sends questions to your API
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

#Page Setup - Title & Disclaimer
st.set_page_config(page_title="Behörden-Bot", page_icon="🇩🇪")
st.title("Behörden-Bot")
st.caption("Questions about German bureaucracy, answered from official sources. "
           "Not legal advice: always confirm with the responsible office.")

if "messages" not in st.session_state:
    st.session_state.messages = []                  #this is streamlit memory and it can handle multiple reruns everytime we ask a new question

for m in st.session_state.messages:                 #the script reruns everytime, so chat history has to be redrawn everytime
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if question := st.chat_input("e.g. How do I register my address in Berlin?"):          #this is the textbox where we put the input and ":=" is a walrus operator which saves the value and checks it in the same step
    st.session_state.messages.append({"role": "user", "content": question})            #runs only when a new question is sent everytime
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching official sources..."):
            data = requests.post(f"{API_URL}/ask", json={"question": question}, timeout=300).json()    #sends the questions to the model
        text = data["answer"]
        if data["sources"]:
            text += "\n\n**Sources**\n" + "\n".join(
                f"[{s['n']}] [{s['title']}]({s['url']})" for s in data["sources"])
        st.markdown(text)
    st.session_state.messages.append({"role": "assistant", "content": text})