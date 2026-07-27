"""
rag_chain.py
- 검색된 문맥 + 질문을 프롬프트에 넣어 LLM이 답변하게 하는 RAG 체인 (LangChain LCEL)
- LLM은 Upstage Solar / Hugging Face / Google Gemini를 지원
"""

import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_upstage import ChatUpstage
from langchain_google_genai import ChatGoogleGenerativeAI

# .env 파일 로드
load_dotenv()


def format_docs(docs) -> str:
    """검색된 문서 객체들에서 텍스트만 뽑아 하나의 문자열로 결합"""
    return "\n\n".join(doc.page_content for doc in docs)


PROMPT = ChatPromptTemplate.from_template(
    """
당신은 KDT 훈련생들을 위한 전문적이고 친절한 행정 도우미 챗봇입니다.
아래 제공된 [문맥(Context)]만을 바탕으로 훈련생의 [질문]에 답변해 주세요.
문맥에 없는 내용은 절대 추측하거나 지어내지 말고, "제공된 규정에서는 해당 내용을 찾을 수 없습니다."라고 답변하세요.

[문맥]
{context}

[질문]
{question}

[답변]
"""
)


def get_llm(llm_key: str = "gemini"):
    """llm_key에 따라 적절한 LLM 객체를 반환"""
    if llm_key == "solar":
        model = os.environ.get("UPSTAGE_MODEL", "solar-pro")
        return ChatUpstage(model=model)

    if llm_key == "hf_open":
        repo_id = os.environ.get("HF_MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")
        endpoint = HuggingFaceEndpoint(
            repo_id=repo_id,
            task="text-generation",
            huggingfacehub_api_token=os.environ.get("HF_TOKEN"),
            max_new_tokens=512,
            temperature=0.01,
        )
        return ChatHuggingFace(llm=endpoint)

    if llm_key == "gemini":
        # gemini-2.5-flash: 신규 발급 API 키에서 사용 제한됨
        # gemini-1.5-flash: 서비스 완전 종료(404)
        # -> gemini-2.5-flash-lite 또는 gemini-flash-latest 사용
        model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash-lite")
        return ChatGoogleGenerativeAI(model=model, temperature=0)

    raise ValueError(f"알 수 없는 llm_key: {llm_key} (가능한 값: 'solar', 'hf_open', 'gemini')")


def get_rag_chain(retriever, llm_key: str = "gemini"):
    print(f"\n[RAG Chain] LLM 로드 중... (llm_key={llm_key})")
    llm = get_llm(llm_key)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )

    print("[RAG Chain] RAG 파이프라인 조립 완료")
    return rag_chain


if __name__ == "__main__":
    from chunker import chunk_pages
    from loader import load_pdf_directory
    from retriever import get_or_build_store, get_retriever

    try:
        print("RAG 체인(LLM) 단독 테스트를 시작합니다...")

        pages = load_pdf_directory("data/raw")
        chunks = chunk_pages(pages)

        store = get_or_build_store("faiss", "snunlp", chunks)
        retriever = get_retriever(store, search_type="similarity", k=3)

        query = "병가를 쓰려면 어떤 서류를 내야 해?"

        for llm_key in ("solar", "hf_open", "gemini"):
            print(f"\n================== [{llm_key}] ==================")
            try:
                chain = get_rag_chain(retriever, llm_key=llm_key)
                print(f"질문: {query}")
                answer = chain.invoke(query)
                print(f"답변: {answer}")
            except Exception as e:
                print(f"[에러] {llm_key} 호출 실패: {e}")

    except Exception as e:
        print(f"에러 발생: {e}")