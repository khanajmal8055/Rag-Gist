import time

from dotenv import load_dotenv
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_postgres import PGVector
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv(override=True)

# if  __name__ == "__main__":
#     print("Ingesting...")

#     loader = UnstructuredLoader(
#         file_path="medium_blog.txt",
#     )

#     documents = loader.load()

#     print("Splitting....")

#     text_splitter = CharacterTextSplitter(
#         separator="\n\n",
#         chunk_size=1800,
#         chunk_overlap=150
#     )

#     texts = text_splitter.split_documents(documents)
#     print(f"created {len(texts)} chunks")

#     embedding = GoogleGenerativeAIEmbeddings(
#         model="gemini-embedding-2",
#         output_dimensionality=768,
#     )

#     print(len(embedding.embed_query("Ping")))

#     # print(texts[0 : 20])

#     vectorstore = PGVector.from_documents(
#         documents=texts[0 : 20],
#         embedding=embedding,
#         connection="postgresql+psycopg://postgres:password@localhost:5432/rag-gist",
#         collection_name="rag_gist_docs",
#         use_jsonb=True
#     )

#     # batch_size = 10
#     # for i in range(0, len(texts), batch_size):
#     #     batch = texts[i : i + batch_size]
#     #     ids = [f"medium_blog:{i + j}" for j in range(len(batch))]

#     #     for attempt in range(5):
#     #         try:
#     #             vectorstore.add_documents(batch, ids=ids)
#     #             print(f"Stored chunks {i}..{i + len(batch) - 1}")
#     #             break
#     #         except Exception as exc:
#     #             if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
#     #                 wait = 35 * (attempt + 1)
#     #                 print(f"429 at chunk {i}; sleeping {wait}s...")
#     #                 time.sleep(wait)
#     #             else:
#     #                 raise
#     #     time.sleep(4)
COLLECTION_NAME = "rag_gist_docs"
SLICE_SIZE = 20

if __name__ == "__main__":
    print("Ingesting...")
    loader = UnstructuredLoader(file_path="medium_blog.txt")
    documents = loader.load()

    print("Splitting....")
    text_splitter = CharacterTextSplitter(
        separator="\n\n",
        chunk_size=1800,
        chunk_overlap=150,
    )
    texts = text_splitter.split_documents(documents)
    total = len(texts)
    print(f"created {total} chunks")

    embedding = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2",
        output_dimensionality=768,
    )
    print("Ping dim:", len(embedding.embed_query("Ping")))

    first_end = min(SLICE_SIZE, total)
    first_batch = texts[0:first_end]
    first_ids = [f"medium_blog:{i}" for i in range(first_end)]

    vectorstore = PGVector.from_documents(
        documents=first_batch,
        embedding=embedding,
        connection="postgresql+psycopg://postgres:password@localhost:5432/rag-gist",
        collection_name=COLLECTION_NAME,
        ids=first_ids,
        use_jsonb=True,
    )
    print(f"Stored initial chunks 0..{first_end - 1}")

    for start in range(first_end, total, SLICE_SIZE):
        end = min(start + SLICE_SIZE, total)
        batch = texts[start:end]
        ids = [f"medium_blog:{i}" for i in range(start, end)]

        for attempt in range(5):
            try:
                vectorstore.add_documents(batch, ids=ids)
                print(f"Stored chunks {start}..{end - 1}")
                break
            except Exception as exc:
                if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                    wait = 65 * (attempt + 1)
                    print(f"429 at {start}..{end - 1}; sleeping {wait}s...")
                    time.sleep(wait)
                else:
                    raise

        if end < total:
            print("Sleeping 65s to reset rolling free-tier window...")
            time.sleep(65)
   







