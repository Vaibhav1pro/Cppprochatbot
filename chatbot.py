import streamlit as st
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# page configuration
st.set_page_config(page_title="C++ RAG Chatbot")
st.title("C++ RAG Chatbot")
st.write("ask any question related to C++ and get answers based on the documents provided")

#chache document loading
@st.cache_resource
def load_vectorstore():
    # load documents
    loader = TextLoader("C++_Introduction.txt",encoding="utf-8")
    documents = loader.load()

    # split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    finalDocuments = text_splitter.split_documents(documents)

    # create embeddings and vectorstore
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = FAISS.from_documents(finalDocuments, embeddings)
    return db
#Load vectorstore
db = load_vectorstore()
# get user query and perform similarity search
query = st.text_input("Enter your query:")
if query:
    docs = db.similarity_search(query,k=3)
    st.subheader("Retrive context from documents:")
    for i,doc in enumerate(docs):
        st.write(f"**Result {i+1}:**")
        st.write(doc.page_content)
        st.write("\n")