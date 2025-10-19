from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

# 샘플 문서
docs = [
    Document(page_content="LangChain은 LLM 파이프라인을 쉽게 조립할 수 있도록 돕는 프레임워크다."),
    Document(page_content="LangGraph는 상태 기반의 워크플로우를 시각적으로 구성할 수 있다."),
]

# 텍스트 분할
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
splits = splitter.split_documents(docs)

# 임베딩
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = FAISS.from_documents(splits, embeddings)
retriever = vector_store.as_retriever(k=3)


# RAG 응답 모델
class RAGAnswer(BaseModel):
    summary: str = Field(description="짧고 간결한 요약문")
    key_points: list[str] = Field(description="핵심 요점 목록")


# RAG 체인 구성
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)\
    .with_structured_output(RAGAnswer)

prompt = ChatPromptTemplate.from_template(
    """다음 컨텍스트만 사용해서 JSON 형식으로 대답해줘.
컨텍스트:
{context}

질문: {question}
"""
)

rag_chain = (
    {
        "context": retriever
          | (lambda docs: "\n\n".join(d.page_content for d in docs)),
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
)

response = rag_chain.invoke("LangChain과 LangGraph의 차이를 요약해줘.")
print(response.dict())
