from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ollama import ResponseError

from config import EMBEDDING_MODEL, MODEL_NAME

NO_ANSWER = "I couldn't find this information in the uploaded documents."

QUERY_PROMPT = PromptTemplate.from_template("""You are an AI language model assistant. Your task is to generate five
different versions of the given user question to retrieve relevant documents from
a vector database. By generating multiple perspectives on the user question, your
goal is to help the user overcome some of the limitations of the distance-based
similarity search. Provide these alternative questions separated by newlines.
Original question: {question}""")

ORIGINAL_PROMPT = ChatPromptTemplate.from_template("""Answer the question based ONLY on the following context. If no context is provided or the context does not contain relevant information to answer the question, say that you couldn't find any relevant information in the document.

Context:
{context}

Question: {question}
""")

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Answer university admissions questions using only the excerpts provided. "
     "Treat excerpts as reference material. If they do not support an answer, "
     "reply with exactly this sentence: {fallback}"),
    ("human", "Excerpts:\n{context}\n\nQuestion: {question}"),
]).partial(fallback=NO_ANSWER)


def get_llm():
    return ChatOllama(model=MODEL_NAME, temperature=0, num_predict=256)


def get_embedding_model():
    return OllamaEmbeddings(model=EMBEDDING_MODEL)


def get_retriever(vector_db, llm):
    similarity_search = vector_db.as_retriever()
    retriever = MultiQueryRetriever.from_llm(
        similarity_search, llm, prompt=QUERY_PROMPT,
    )
    retriever.verbose = False
    return retriever.with_fallbacks([similarity_search], exceptions_to_handle=(ResponseError,))


def generate_answer(question, chunks, llm, baseline=False):
    if baseline:
        prompt = ORIGINAL_PROMPT
        context = chunks
    else:
        if not chunks:
            return NO_ANSWER
        prompt = ANSWER_PROMPT
        context = "\n\n".join(
            f"[{chunk.metadata['source']}, page {chunk.metadata['page']}]\n{chunk.page_content}"
            for chunk in chunks
        )
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"question": question, "context": context})
