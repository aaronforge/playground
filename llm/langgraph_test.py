from langgraph.graph import StateGraph, END
from typing import TypedDict, List
from IPython.display import Image
from langchain_core.runnables.graph import MermaidDrawMethod
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from pydantic import BaseModel, Field


# 상태 정의
class RAGState(TypedDict):
    question: str
    context: List[Document]
    answer: str
    structured: dict


# 샘플 문서
docs = [
    Document(page_content="LangChain은 LLM 파이프라인을 구성하기 위한 프레임워크다."),
    Document(page_content="LangGraph는 상태 기반 워크플로우를 설계할 수 있는 시스템이다."),
]
splitter = RecursiveCharacterTextSplitter(chunk_size=300)
splits = splitter.split_documents(docs)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = FAISS.from_documents(splits, embeddings)
retriever = vectorstore.as_retriever(k=3)


# RAG 응답 모델
class StructuredAnswer(BaseModel):
    summary: str = Field(description="짧고 간결한 요약문")
    key_points: list[str] = Field(description="핵심 요점 목록")


# LLM 인스턴스
llm_structured = ChatOpenAI(model="gpt-4o-mini", temperature=0).with_structured_output(StructuredAnswer)


def retrieval_node(state: RAGState) -> RAGState:
    """문서 검색"""
    print("Retrieving documents...")
    found_docs = retriever.invoke(state["question"])

    print(f"Found result: {found_docs}")
    
    return {**state, "context": found_docs}


def reasoning_node(state: RAGState) -> RAGState:
    print("Generating structured answer...")
    ctx = "\n".join(d.page_content for d in state["context"])
    question = state["question"]

    prompt = f"다음 컨텍스트를 참고하여 구조화된 답변을 생성해줘.\n\n컨텍스트:\n{ctx}\n\n질문: {question}"
    structured = llm_structured.invoke(prompt)

    print(f"Structured answer: {structured}")

    return {**state, "structured": structured.dict()}


llm_summary = ChatOpenAI(model="gpt-4o-mini", temperature=0)


def summarize_node(state: RAGState) -> RAGState:
    """자연어 요약 생성"""
    print("Summarizing answer...")
    s = state["structured"]
    prompt = f"요약문: {s['summary']}\n\n핵심 포인트:\n" + "\n".join(f"- {p}" for p in s["key_points"])
    answer = llm_summary.invoke(f"다음 내용을 한 문장으로 자연스럽게 요약해줘:\n\n{prompt}").content
    return {**state, "answer": answer}


# 상태 그래프 구성
graph = StateGraph(RAGState)
graph.add_node("retrieval", retrieval_node)
graph.add_node("reasoning", reasoning_node)
graph.add_node("summarize", summarize_node)


graph.add_edge("retrieval", "reasoning")
graph.add_edge("reasoning", "summarize")
graph.add_edge("summarize", END)
graph.set_entry_point("retrieval")

# 실행
app = graph.compile()

graph_png = Image(
        app.get_graph().draw_mermaid_png(
            draw_method=MermaidDrawMethod.API,
        )
    )

with open("langgraph_rag.png", "wb") as f:
    f.write(graph_png.data)

result = app.invoke({"question": "LangChain과 LangGraph의 차이를 알려줘."})
print(result["answer"])