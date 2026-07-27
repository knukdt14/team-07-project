"""
rag_chain.py
- 검색된 문맥 + 질문을 프롬프트에 넣어 LLM이 답변하게 하는 RAG 체인 (LangChain LCEL)
- LLM은 Upstage Solar / Hugging Face 공개 모델 / Google Gemini를 get_llm(llm_key)로 동일하게 다룸
"""

import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_upstage import ChatUpstage

# .env 파일에서 UPSTAGE_API_KEY, HF_TOKEN, GOOGLE_API_KEY 로드
load_dotenv()


def format_docs(docs) -> str:
    """검색된 문서 객체들에서 텍스트만 뽑아 하나의 문자열로 결합"""
    return "\n\n".join(doc.page_content for doc in docs)


PROMPT = ChatPromptTemplate.from_template(
    """
당신은 KDT 훈련생들을 위한 전문적이고 친절한 행정 도우미 챗봇입니다.
아래 제공된 [문맥(Context)]만을 바탕으로 훈련생의 [질문]에 답변해 주세요.
문맥에 없는 내용은 절대 추측하거나 지어내지 말고, "제공된 규정에서는 해당 내용을 찾을 수 없습니다."라고 답변하세요.
답변은 반드시 한국어로만 작성하고, 다른 언어(중국어, 영어 등)를 절대 섞지 마세요.

[문맥]
{context}

[질문]
{question}

[답변]
"""
)


def get_llm(llm_key: str = "solar"):
    """LLM 비교용 - key만 바꾸면 동일한 체인에서 다른 모델을 쓸 수 있음"""
    if llm_key == "solar":
        # 모델명은 Upstage 콘솔(console.upstage.ai) 기준 최신 이름을 한 번 확인하세요.
        # 이름이 바뀌었다면 .env에 UPSTAGE_MODEL=원하는모델명 을 추가하면 됩니다.
        model = os.environ.get("UPSTAGE_MODEL", "solar-pro2")
        return ChatUpstage(model=model)

    if llm_key == "hf_open":
        # 무료 Inference API는 모델별 가용성이 자주 바뀝니다.
        # 404/503이 나면 .env에 HF_MODEL_ID=다른모델 (예: MLP-KTLim/llama-3-Korean-Bllossom-8B)을
        # 추가해서 바꿔보세요.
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
        # 모델명이 바뀌면 .env에 GEMINI_MODEL=원하는모델명 을 추가하면 됩니다.
        model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        return ChatGoogleGenerativeAI(model=model, temperature=0.01)

    raise ValueError(f"알 수 없는 llm_key: {llm_key} (가능한 값: 'solar', 'hf_open', 'gemini')")


def get_rag_chain(retriever, llm_key: str = "solar"):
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
    # --- 단독 테스트 코드 ---
    from chunker import chunk_pages
    from loader import load_pdf_directory
    from retriever import get_or_build_store, get_retriever

    try:
        print("RAG 체인(LLM) 단독 테스트를 시작합니다...")

        pages = load_pdf_directory("data/raw")
        chunks = chunk_pages(pages)

        # 이미 만들어둔 faiss_db_snunlp가 있으면 재사용, 없으면 새로 구축
        store = get_or_build_store("faiss", "snunlp", chunks)
        retriever = get_retriever(store, search_type="similarity", k=3)

        query = "병가를 쓰려면 어떤 서류를 내야 해?"

        for llm_key in ("solar", "hf_open"):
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
