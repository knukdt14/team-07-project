import os
from dotenv import load_dotenv
from langchain_upstage import ChatUpstage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# .env 파일에서 UPSTAGE_API_KEY 로드
load_dotenv()

def format_docs(docs):
    """검색된 문서 객체들에서 텍스트만 뽑아 하나의 문자열로 결합"""
    return "\n\n".join(doc.page_content for doc in docs)

def get_rag_chain(retriever):
    print("\n[RAG Chain] Upstage Solar-pro3 LLM 로드 중...")
    
    # 1. Upstage LLM 초기화
    llm = ChatUpstage(model="solar-pro3")

    # 2. 프롬프트 엔지니어링: 환각(Hallucination) 방지 규칙 적용
    prompt = ChatPromptTemplate.from_template("""
    당신은 KDT 훈련생들을 위한 전문적이고 친절한 행정 도우미 챗봇입니다.
    아래 제공된 [문맥(Context)]만을 바탕으로 훈련생의 [질문]에 답변해 주세요.
    문맥에 없는 내용은 절대 추측하거나 지어내지 말고, "제공된 규정에서는 해당 내용을 찾을 수 없습니다."라고 답변하세요.

    [문맥]
    {context}

    [질문]
    {question}

    [답변]
    """)

    # 3. LCEL(LangChain Expression Language) 체인 조립
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    print("[RAG Chain] RAG 파이프라인 조립 완료 ✅")
    return rag_chain

if __name__ == "__main__":
    # --- 팀원 A의 단독 테스트 코드 ---
    from embedder import get_embedding_model
    from retriever import get_retriever
    from langchain_community.vectorstores import FAISS

    try:
        print("🚀 RAG 체인(LLM) 단독 테스트를 시작합니다...")
        
        # 1. 아까 만들어둔 임베딩 모델과 로컬 FAISS DB 로드
        embeddings = get_embedding_model("snunlp")
        test_faiss_db = FAISS.load_local(
            folder_path="./faiss_db_snunlp",
            embeddings=embeddings,
            allow_dangerous_deserialization=True
        )
        
        # 2. 가장 성능이 좋았던 세팅으로 리트리버 준비 (예: k=3)
        retriever = get_retriever(test_faiss_db, search_type="similarity", k=3)
        
        # 3. RAG 체인 생성 (LLM 연결)
        chain = get_rag_chain(retriever)
        
        # 4. 질문 투척!
        query = "병가를 쓰려면 어떤 서류를 내야 해?"
        print(f"\n❓ 사용자 질문: {query}")
        print("💬 Solar-pro3 모델이 답변을 생성 중입니다...\n")
        
        answer = chain.invoke(query)
        
        print("================== [최종 답변] ==================")
        print(answer)
        print("=================================================")
        
    except Exception as e:
        print(f"❌ 에러 발생: {e}")