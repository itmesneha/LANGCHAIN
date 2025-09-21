import requests
import streamlit as st 

def get_ollama_response_essay(input_text):
    response = requests.post('http://localhost:8000/essay',
    json={'topic': input_text})

    return response.json()['essay']

def get_ollama_response_poem(input_text):
    response = requests.post('http://localhost:8000/poem',
    json={'topic': input_text})

    return response.json()['poem']

st.title('Langchain Demo with Gemma 3:1B')
input_text_essay = st.text_input('Write me an essay about...')

if input_text_essay:
    st.write(get_ollama_response_essay(input_text_essay))

input_text_poem = st.text_input('Write me a poem about...')

if input_text_poem:
    st.write(get_ollama_response_poem(input_text_poem))