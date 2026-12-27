from langchain_postgres import PGVector
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2",
    output_dimensionality=768,
)

llm = ChatGoogleGenerativeAI(model = "gemini-3.5-flash-lite")


vectore_strore = PGVector(
    embeddings=embeddings,
    collection_name="rag_gist_docs",
    connection="postgresql+psycopg://postgres:password@localhost:5432/rag-gist",
    use_jsonb=True
)

retriever = vectore_strore.as_retriever(search_kwargs={"k":3})

prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context :

    {context}

    Question: {question}

    Provide a detailed answer....
    """
)

def format_doc(docs):
     """Format retrieved documents into a single string."""
     return "\n\n".join(doc.page_content for doc in docs)



def retrieval_chain_without_lcel(query: str):
    """
    Simple retrieval chain without LCEL.
    Manually retrieves documents, formats them, and generates a response.

    Limitations:
    - Manual step-by-step execution
    - No built-in streaming support
    - No async support without additional code
    - Harder to compose with other chains
    - More verbose and error-prone
    """
    docs = retriever.invoke(query)

    context = format_doc(docs)

    messages = prompt_template.format_messages(context=context , question=query)

    response = llm.invoke(messages)

    return response.content


def retrieval_chain_with_lcel():
     """
        Create a retrieval chain using LCEL (LangChain Expression Language).
        Returns a chain that can be invoked with {"question": "..."}

        Advantages over non-LCEL approach:
        - Declarative and composable: Easy to chain operations with pipe operator (|)
        - Built-in streaming: chain.stream() works out of the box
        - Built-in async: chain.ainvoke() and chain.astream() available
        - Batch processing: chain.batch() for multiple inputs
        - Type safety: Better integration with LangChain's type system
        - Less code: More concise and readable
        - Reusable: Chain can be saved, shared, and composed with other chains
        - Better debugging: LangChain provides better observability tools
    """

     runnable_chain = (
          RunnablePassthrough.assign(
               context=itemgetter("question") | retriever | format_doc
          )
          | prompt_template
          | llm
          | StrOutputParser()
     )
     return runnable_chain



if __name__ == "__main__": 
     print("Retrieving...")

     query = "what is pinecone in Machine learning"

     print("\n" + "=" * 70)
     print("IMPLEMENTATION 0: Raw LLM Invocation (No RAG)")
     print("=" * 70)
     result_raw = llm.invoke([HumanMessage(content=query)])
     print("\nAnswer:")
     print(result_raw.content)


     print("\n" + "=" * 70)
     print("IMPLEMENTATION 1: Without LCEL")
     print("=" * 70)
     result_without_lcel = retrieval_chain_without_lcel(query)
     print("\nAnswer:")
     print(result_without_lcel)

     print("\n" + "=" * 70)
     print("IMPLEMENTATION 1: Without LCEL")
     print("=" * 70)
     chain_with_lcel = retrieval_chain_with_lcel()
     result_with_lcel = chain_with_lcel.invoke({"question" : query})
     print("\nAnswer:")
     print(result_with_lcel)
