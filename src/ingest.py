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

if __name__ == "__main__":
    text = load_pdf("E:\RAG_project\Data\Attention_is_all_you_need.pdf")
    chunks = chunk_text(text)
    print(f"Total chunks: {len(chunks)}")
    print("First chunk:")
    print(chunks[0])