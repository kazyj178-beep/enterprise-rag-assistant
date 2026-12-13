import os
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from backend.ingest import get_api_key, CHROMA_DIR

PROMPT_TEMPLATE = """You are an enterprise HR and policy knowledge assistant.
Answer the user's question strictly using the provided context below.
If the answer is not in the context, state that the provided documents do not contain that information.

Context:
{context}

Question: {question}
Answer:"""

def ask_rag(question: str, k: int = 4) -> dict:
    api_key = get_api_key()

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )

    docs = vectorstore.similarity_search(question, k=k)
    context = "\n\n---\n\n".join(doc.page_content for doc in docs)

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0,
        google_api_key=api_key
    )

    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    chain = prompt | llm
    response = chain.invoke({"context": context, "question": question})

    answer_text = response.content
    if isinstance(answer_text, list):
        answer_text = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in answer_text
        )

    sources = [
        {
            "source": os.path.basename(doc.metadata.get("source", "unknown")),
            "page": doc.metadata.get("page", 0) + 1,
            "snippet": doc.page_content[:180] + "..."
        }
        for doc in docs
    ]

    return {"answer": str(answer_text), "sources": sources}