from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdf(path):
    loader = PyPDFLoader(path)
    pages = loader.load()
    text = "\n".join(page.page_content for page in pages)
    return text

def chunk_text(text,chunk_size=500,overlap=50):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size,chunk_overlap=overlap)
    return splitter.split_text(text)
    
    