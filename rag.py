import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

DOCUMENT_PATH = "speech.txt"
CHROMA_DB_PATH = "./chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_MODEL = "mistral"

def rag_pipeline(document_path: str, db_path: str):
    loader = TextLoader(document_path)
    documents = loader.load()

    print(f"Loaded {len(documents)} documents.")

    text_splitter = CharacterTextSplitter(
        separator="\n\n",
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
    )
    chunks = text_splitter.split_documents(documents)

    embeddings =HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    vectorstore =Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=db_path
    )

    print(f"Vector store saved at {db_path}")

    llm = Ollama(model=OLLAMA_MODEL)

    retriever = vectorstore.as_retriever()

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )

    return qa_chain

def run_qa_system(qa_chain):
    while True:
        question = input("Your Question: ")
        if question.lower() in ["bye"]:
            break
        if not question.strip():
            continue

        result = qa_chain.invoke({"query": question})

        print("\nAnswer:", result["result"])
        print("\nSources:")
        for i, doc in enumerate(result["source_documents"]):
            print(f"- {doc.metadata.get('source', 'N/A')}")
            print(f"  {doc.page_content[:150]}...\n")

if __name__ == "__main__":
    qa_chain = rag_pipeline(DOCUMENT_PATH, CHROMA_DB_PATH)
    run_qa_system(qa_chain)
