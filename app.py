# import os
# import streamlit as st
# from langchain_groq import ChatGroq
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain.chains.combine_documents import create_stuff_documents_chain
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_community.vectorstores import FAISS
# from langchain_community.document_loaders import pyPDFDirectoryLoader
# from langchain_google_genai import GoogleGenerativeAIEmbeddings



# from dotenv import load_dotenv

# load_dotenv()

# ##loading the api keys
# groq_api_key = os.getenv("GROQ_API_KEY")
# os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")


# st.title("Document Q&A with Groq and Gemma model")

# llm = ChatGroq(model="gemma2-9b-it", api_key=groq_api_key)

# prompt = ChatPromptTemplate.from_template(
# """
# Answer the questions based on the provided context only.
# Please provide the most accurate response based on the question
# <context>
# {context}
# </context>
# Questions:{input}
# """
# )

# def vector_embeddings():
#     ##we will be making up a session thing to store the things so that we dont have to reload the embeddings everytime
#     if "vector_store" not in st.session_state:
#         st.session_state.embeddings = GoogleGenerativeAIEmbeddings(model="models/embeddings-gecko-001")
#         st.session_state.loader=pyPDFDirectoryLoader("./us-census")
#         st.session_statedocuments = st.session_state.loader.load()
#         st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
#         st.session_state.texts = st.session_state.text_splitter.split_documents(st.session_state.documents)
#         st.session_state.vector_store = FAISS.from_documents(st.session_state.texts, st.session_state.embeddings)
#         ##setting up a retriever

# prompt1=st.text_input("Enter your question here")

# if st.button("Create Vector Store"):
#     with st.spinner("Creating vector store..."):
#         vector_embeddings()
#     st.success("Vector store created successfully!")
    

# import time

# if prompt1:
#     document_chain=create_stuff_documents_chain(llm, prompt)
#     retriever=st.session_state.vector_store.as_retriever()
#     retrieval_chain=create_retrieval_chain(retriever, document_chain)

#     start=time.process_time()
#     response=retrieval_chain.invoke({'input':prompt1})
#     end=time.process_time()
#     st.write(response['output'])
#     st.write(f"Time taken to answer the question: {end-start} seconds")
#     with st.expander("Document Similarity Search"):
#                 for i, doc in enumerate(response["context"]):
#                     st.write(doc.page_content)
#                     st.write("--------------------------------")

import os
import streamlit as st
from langchain_groq import ChatGroq
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.embeddings import HuggingFaceEmbeddings  # Changed to HuggingFace

from dotenv import load_dotenv

load_dotenv()

##loading the api keys
groq_api_key = os.getenv("GROQ_API_KEY")

st.title("Document Q&A with Groq and Gemma model")

llm = ChatGroq(model="gemma2-9b-it", api_key=groq_api_key)

prompt = ChatPromptTemplate.from_template(
"""
Answer the questions based on the provided context only.
Please provide the most accurate response based on the question
<context>
{context}
</context>
Questions:{input}
"""
)

def vector_embeddings():
    ##we will be making up a session thing to store the things so that we dont have to reload the embeddings everytime
    if "vector_store" not in st.session_state:
        st.session_state.embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2"  # Free Hugging Face embedding model
        )
        st.session_state.loader = PyPDFDirectoryLoader("./us-census")
        st.session_state.documents = st.session_state.loader.load()
        st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        st.session_state.texts = st.session_state.text_splitter.split_documents(st.session_state.documents)
        st.session_state.vector_store = FAISS.from_documents(st.session_state.texts, st.session_state.embeddings)

prompt1=st.text_input("Enter your question here")

if st.button("Create Vector Store"):
    with st.spinner("Creating vector store..."):
        vector_embeddings()
    st.success("Vector store created successfully!")

import time

if prompt1:
    document_chain=create_stuff_documents_chain(llm, prompt)
    retriever=st.session_state.vector_store.as_retriever()
    retrieval_chain=create_retrieval_chain(retriever, document_chain)

    start=time.process_time()
    response=retrieval_chain.invoke({'input':prompt1})
    end=time.process_time()
    st.write(response['answer'])
    st.write(f"Time taken to answer the question: {end-start} seconds")
    with st.expander("Document Similarity Search"):
                for i, doc in enumerate(response["context"]):
                    st.write(doc.page_content)
                    st.write("--------------------------------")