import streamlit as st 

st.title("RAG pdf chatbot ")

question = st.text_input("Ask a question")

if st.button("Ask"):
    st.write(question)