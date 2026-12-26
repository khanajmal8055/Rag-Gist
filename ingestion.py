from dotenv import load_dotenv
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_postgres import PGVector
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

if  __name__ == "__main__":
    print("Ingesting...")

    loader = UnstructuredLoader(
        file_path="medium_blog.txt",
    )

    documents = loader.load()

    print("Splitting....")

    text_splitter = CharacterTextSplitter(
        separator="\n\n",
        chunk_size=1000,
        chunk_overlap=0
    )

    texts = text_splitter.split_documents(documents)
    print(f"created {len(texts)} chunks")

    embedding = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        output_dimensionality=768,
    )

    PGVector.from_documents(
        documents=texts,
        embedding=embedding,
        connection="postgresql+psycopg://postgres:password@localhost:5432/rag-gist",
        collection_name="rag-gist",
        use_jsonb=True
    )







