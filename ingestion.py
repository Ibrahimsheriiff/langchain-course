from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.document_loaders import WebBaseLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

urls = [
    "https://humanrights.gov.au/human-rights-education/stats-and-facts-about-discrimination/statistics-about-gender-equality"
    "https://www.intereconomics.eu/contents/year/2017/number/1/article/gender-equality-in-decision-making-positions-the-efficiency-gains.html",
    "https://equalityinsights.org/ei-shorthand/the-state-of-gender-equality/",
    "https://humanrights.gov.au/know-your-rights/understanding-human-rights/Australian-Human-Rights-Assessment-2026/gender-equality",
]

docs = [WebBaseLoader(url).load() for url in urls]
docs_list = [item for sublist in docs for item in sublist]

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=250,
    chunk_overlap=0,
)
doc_splits = text_splitter.split_documents(docs_list)

# Initialize Google embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(
    documents=doc_splits,
    collection_name="rag-chroma",
    embedding=embeddings,
    persist_directory="./.chroma",
)

retriever = Chroma(
    collection_name="rag-chroma",
    persist_directory="./.chroma",
    embedding_function=embeddings,
).as_retriever()