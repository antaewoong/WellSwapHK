#!/usr/bin/env python3
"""
WellSwapHK AI Server - 홍콩 보험 거래 플랫폼 AI 백엔드
Hong Kong Insurance Trading Platform with AI Evaluation
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import os
import time
import json
import logging
from datetime import datetime, timedelta
import asyncio
import httpx

# 환경변수 로드
from dotenv import load_dotenv
load_dotenv()

# AI 및 데이터 처리
import openai
from supabase import create_client, Client
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

# 이미지 처리
from PIL import Image
import cv2
import base64
import io

# 로깅 설정
os.makedirs("logs", exist_ok=True)  # 로그 폴더 자동 생성
logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/wellswaphk-ai.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("WellSwapHK-AI")

# FastAPI 앱 초기화
app = FastAPI(
    title="WellSwapHK AI Server",
    description="Hong Kong Insurance Trading Platform - AI Backend",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS 설정
CORS_ORIGINS = json.loads(os.getenv("CORS_ORIGINS", '["http://localhost:3000"]'))
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 전역 변수
supabase: Optional[Client] = None
openai_client: Optional[openai.OpenAI] = None

# Pydantic 모델들
class InsuranceEvaluationRequest(BaseModel):
    insurance_type: str = Field(..., description="보험 종류 (savings, investment_linked, whole_life)")
    premium: float = Field(..., description="월 보험료 (USD)")
    duration: int = Field(..., description="납입 기간 (개월)")
    current_value: float = Field(..., description="현재 해지 환급금 (USD)")
    company: str = Field(..., description="보험사명")
    policy_details: Dict[str, Any] = Field(default_factory=dict, description="보험 상세 정보")

class InsuranceEvaluationResponse(BaseModel):
    current_value: float
    projected_value: float
    projected_yield: float
    ai_score: int
    risk_level: str
    recommendations: List[str]
    processing_time: float

class DocumentAnalysisRequest(BaseModel):
    document_type: str = Field(..., description="문서 종류")
    image_data: str = Field(..., description="Base64 인코딩된 이미지")
    extract_fields: List[str] = Field(default_factory=list, description="추출할 필드 목록")

class DocumentAnalysisResponse(BaseModel):
    extracted_data: Dict[str, Any]
    confidence_score: float
    processing_time: float

class MarketAnalysisRequest(BaseModel):
    analysis_type: str = Field(..., description="분석 유형")
    region: str = Field(default="hong_kong", description="지역")
    insurance_types: List[str] = Field(default_factory=list, description="보험 종류 목록")
    time_period: str = Field(default="12_months", description="분석 기간")

class MatchingRequest(BaseModel):
    buyer_preferences: Dict[str, Any] = Field(..., description="구매자 선호도")
    available_policies: List[Dict[str, Any]] = Field(..., description="가용 보험 상품")

class RiskAssessmentRequest(BaseModel):
    transaction_data: Dict[str, Any] = Field(..., description="거래 데이터")

# 초기화 함수들
async def initialize_services():
    """서비스 초기화"""
    global supabase, openai_client
    
    try:
        # Supabase 초기화
        supabase_url = os.getenv("SUPABASE_URL")
        supabase_key = os.getenv("SUPABASE_SERVICE_KEY")
        if supabase_url and supabase_key:
            supabase = create_client(supabase_url, supabase_key)
            logger.info("✅ Supabase 연결 성공")
        else:
            logger.warning("⚠️ Supabase 환경변수 누락")
        
        # OpenAI 초기화
        openai_api_key = os.getenv("OPENAI_API_KEY")
        if openai_api_key:
            openai_client = openai.OpenAI(api_key=openai_api_key)
            logger.info("✅ OpenAI 연결 성공")
        else:
            logger.warning("⚠️ OpenAI API 키 누락")
            
    except Exception as e:
        logger.error(f"❌ 서비스 초기화 실패: {str(e)}")

@app.on_event("startup")
async def startup_event():
    """앱 시작 시 실행"""
    logger.info("🚀 WellSwapHK AI Server 시작")
    await initialize_services()
    
    # 로그 디렉토리 생성
    os.makedirs("logs", exist_ok=True)

@app.on_event("shutdown")
async def shutdown_event():
    """앱 종료 시 실행"""
    logger.info("🛑 WellSwapHK AI Server 종료")

# 유틸리티 함수들
def get_supabase_client():
    """Supabase 클라이언트 의존성"""
    if supabase is None:
        raise HTTPException(status_code=500, detail="Supabase not initialized")
    return supabase

def get_openai_client():
    """OpenAI 클라이언트 의존성"""
    if openai_client is None:
        raise HTTPException(status_code=500, detail="OpenAI not initialized")
    return openai_client

async def call_openai_gpt4(prompt: str, system_message: str = None) -> str:
    """OpenAI GPT-4 호출"""
    try:
        client = get_openai_client()
        
        messages = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": prompt})
        
        response = await asyncio.to_thread(
            client.chat.completions.create,
            model="gpt-4",
            messages=messages,
            max_tokens=1000,
            temperature=0.7
        )
        
        return response.choices[0].message.content
        
    except Exception as e:
        logger.error(f"OpenAI API 호출 실패: {str(e)}")
        raise HTTPException(status_code=500, detail=f"AI 처리 실패: {str(e)}")

# API 엔드포인트들

@app.get("/health")
async def health_check():
    """서버 상태 확인"""
    return {
        "status": "healthy",
        "service": "WellSwapHK AI Server",
        "version": "1.0.0",
        "timestamp": datetime.now().isoformat(),
        "supabase_connected": supabase is not None,
        "openai_connected": openai_client is not None
    }

@app.post("/api/insurance/evaluate", response_model=InsuranceEvaluationResponse)
async def evaluate_insurance(request: InsuranceEvaluationRequest):
    """보험 상품 AI 평가"""
    start_time = time.time()
    
    try:
        logger.info(f"보험 평가 요청: {request.company} {request.insurance_type}")
        
        # AI 평가 프롬프트 생성
        system_message = """당신은 홍콩 보험 전문가입니다. 
        보험 상품을 평가하고 투자 가치를 분석해주세요.
        응답은 JSON 형식으로 해주세요."""
        
        prompt = f"""
        다음 보험 상품을 평가해주세요:
        
        보험사: {request.company}
        보험 종류: {request.insurance_type}
        월 보험료: ${request.premium:,.2f}
        납입 기간: {request.duration}개월
        현재 해지환급금: ${request.current_value:,.2f}
        
        다음 항목을 평가해주세요:
        1. 예상 미래 가치 (5년 후)
        2. 예상 수익률 (연평균)
        3. AI 점수 (0-100점)
        4. 리스크 수준 (low/medium/high)
        5. 투자 권장사항 (3개)
        
        JSON 형식으로 응답해주세요.
        """
        
        # AI 호출
        ai_response = await call_openai_gpt4(prompt, system_message)
        
        # AI 응답 파싱 (실제로는 더 정교한 파싱 필요)
        try:
            ai_data = json.loads(ai_response)
        except:
            # AI 응답이 JSON이 아닌 경우 기본값 사용
            ai_data = {
                "projected_value": request.current_value * 1.25,
                "projected_yield": 4.2,
                "ai_score": 75,
                "risk_level": "medium",
                "recommendations": [
                    "장기 보유를 권장합니다",
                    "리밸런싱을 고려해보세요", 
                    "세금 혜택을 활용하세요"
                ]
            }
        
        # 처리 시간 계산
        processing_time = time.time() - start_time
        
        # 응답 생성
        response = InsuranceEvaluationResponse(
            current_value=request.current_value,
            projected_value=ai_data.get("projected_value", request.current_value * 1.2),
            projected_yield=ai_data.get("projected_yield", 4.0),
            ai_score=ai_data.get("ai_score", 70),
            risk_level=ai_data.get("risk_level", "medium"),
            recommendations=ai_data.get("recommendations", ["전문가 상담을 권장합니다"]),
            processing_time=processing_time
        )
        
        # 평가 결과 저장 (Supabase)
        if supabase:
            try:
                await asyncio.to_thread(
                    supabase.table("wellswaphk_ai_evaluations").insert,
                    {
                        "evaluation_data": request.dict(),
                        "ai_response": response.dict(),
                        "processing_time_ms": int(processing_time * 1000),
                        "created_at": datetime.now().isoformat()
                    }
                )
            except Exception as db_error:
                logger.warning(f"DB 저장 실패: {str(db_error)}")
        
        logger.info(f"보험 평가 완료: {processing_time:.2f}초")
        return response
        
    except Exception as e:
        logger.error(f"보험 평가 실패: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/document/analyze", response_model=DocumentAnalysisResponse)
async def analyze_document(request: DocumentAnalysisRequest):
    """보험증서 문서 분석"""
    start_time = time.time()
    
    try:
        logger.info(f"문서 분석 요청: {request.document_type}")
        
        # Base64 이미지 디코딩
        try:
            image_data = base64.b64decode(request.image_data)
            image = Image.open(io.BytesIO(image_data))
            logger.info(f"이미지 크기: {image.size}")
        except Exception as img_error:
            raise HTTPException(status_code=400, detail=f"이미지 처리 실패: {str(img_error)}")
        
        # AI 기반 문서 분석 (GPT-4 Vision 사용 예정)
        system_message = """당신은 보험증서 문서 분석 전문가입니다.
        보험증서에서 중요한 정보를 추출해주세요."""
        
        prompt = f"""
        보험증서 이미지를 분석하여 다음 정보를 추출해주세요:
        
        추출할 필드: {', '.join(request.extract_fields)}
        
        다음 형식으로 JSON 응답해주세요:
        {{
            "policy_number": "보험증서번호",
            "insured_amount": "보험금액",
            "premium": "보험료",
            "policy_start_date": "시작일",
            "policy_end_date": "만료일",
            "insurance_company": "보험사명"
        }}
        """
        
        # 실제로는 GPT-4 Vision API 사용
        # 현재는 mock 데이터 반환
        extracted_data = {
            "policy_number": "HK2024001234",
            "insured_amount": "500000",
            "premium": "2500",
            "policy_start_date": "2024-01-01",
            "policy_end_date": "2044-01-01",
            "insurance_company": "AIA Hong Kong"
        }
        
        processing_time = time.time() - start_time
        
        response = DocumentAnalysisResponse(
            extracted_data=extracted_data,
            confidence_score=85.5,
            processing_time=processing_time
        )
        
        logger.info(f"문서 분석 완료: {processing_time:.2f}초")
        return response
        
    except Exception as e:
        logger.error(f"문서 분석 실패: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/market/analyze")
async def analyze_market(request: MarketAnalysisRequest):
    """시장 분석"""
    start_time = time.time()
    
    try:
        logger.info(f"시장 분석 요청: {request.region} {request.analysis_type}")
        
        # 홍콩 보험 시장 분석
        system_message = """당신은 홍콩 보험 시장 전문 애널리스트입니다.
        최신 시장 동향과 전망을 분석해주세요."""
        
        prompt = f"""
        다음 조건으로 홍콩 보험 시장을 분석해주세요:
        
        지역: {request.region}
        분석 유형: {request.analysis_type}
        보험 종류: {', '.join(request.insurance_types)}
        분석 기간: {request.time_period}
        
        다음 항목을 포함해서 분석해주세요:
        1. 시장 동향
        2. 가격 전망
        3. 리스크 요인
        4. 투자 기회
        
        JSON 형식으로 응답해주세요.
        """
        
        ai_response = await call_openai_gpt4(prompt, system_message)
        
        # Mock 데이터 (실제로는 AI 응답 파싱)
        analysis_result = {
            "region": request.region,
            "trends": {
                "score": 78,
                "outlook": "positive",
                "key_factors": [
                    "금리 상승 영향",
                    "중국 경제 회복",
                    "ESG 투자 증가"
                ]
            },
            "price_forecast": {
                "6_months": "stable",
                "12_months": "slight_increase",
                "24_months": "moderate_growth"
            },
            "recommendations": [
                "저축성 보험 비중 확대",
                "투자연계형 상품 신중 접근",
                "달러 헷지 상품 고려"
            ],
            "processing_time": time.time() - start_time
        }
        
        logger.info(f"시장 분석 완료: {analysis_result['processing_time']:.2f}초")
        return analysis_result
        
    except Exception as e:
        logger.error(f"시장 분석 실패: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/matching/find")
async def find_matching_policies(request: MatchingRequest):
    """보험 상품 매칭"""
    start_time = time.time()
    
    try:
        logger.info("보험 상품 매칭 시작")
        
        buyer_prefs = request.buyer_preferences
        available_policies = request.available_policies
        
        # AI 기반 매칭 알고리즘
        matches = []
        
        for policy in available_policies:
            match_score = 0
            
            # 예산 매칭
            if "budget_range" in buyer_prefs:
                min_budget, max_budget = buyer_prefs["budget_range"]
                policy_value = policy.get("current_value", 0)
                if min_budget <= policy_value <= max_budget:
                    match_score += 30
            
            # 보험 종류 매칭
            if "insurance_type" in buyer_prefs:
                if policy.get("insurance_type") == buyer_prefs["insurance_type"]:
                    match_score += 25
            
            # 수익률 매칭
            if "min_yield" in buyer_prefs:
                policy_yield = policy.get("projected_yield", 0)
                if policy_yield >= buyer_prefs["min_yield"]:
                    match_score += 20
            
            # 보험사 선호도
            if "preferred_companies" in buyer_prefs:
                if policy.get("company") in buyer_prefs["preferred_companies"]:
                    match_score += 15
            
            # 리스크 성향
            if "risk_tolerance" in buyer_prefs:
                # 리스크 매칭 로직 추가
                match_score += 10
            
            if match_score > 50:  # 50점 이상만 매칭
                matches.append({
                    "policy_id": policy.get("policy_id"),
                    "match_score": match_score,
                    "policy_details": policy,
                    "match_reasons": [
                        "예산 범위 적합",
                        "선호 보험사",
                        "목표 수익률 달성"
                    ]
                })
        
        # 점수순 정렬
        matches.sort(key=lambda x: x["match_score"], reverse=True)
        
        processing_time = time.time() - start_time
        
        result = {
            "matches": matches[:10],  # 상위 10개
            "total_candidates": len(available_policies),
            "matched_count": len(matches),
            "processing_time": processing_time
        }
        
        logger.info(f"매칭 완료: {len(matches)}개 상품, {processing_time:.2f}초")
        return result
        
    except Exception as e:
        logger.error(f"매칭 실패: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/risk/assess")
async def assess_risk(request: RiskAssessmentRequest):
    """거래 리스크 평가"""
    start_time = time.time()
    
    try:
        logger.info("리스크 평가 시작")
        
        transaction_data = request.transaction_data
        
        # AI 기반 리스크 평가
        system_message = """당신은 보험 거래 리스크 평가 전문가입니다.
        거래의 리스크를 종합적으로 평가해주세요."""
        
        prompt = f"""
        다음 보험 거래의 리스크를 평가해주세요:
        
        거래 정보: {json.dumps(transaction_data, ensure_ascii=False, indent=2)}
        
        다음 항목을 평가해주세요:
        1. 신용 리스크
        2. 시장 리스크
        3. 운영 리스크
        4. 법적 리스크
        5. 종합 리스크 등급 (low/medium/high)
        6. 리스크 완화 방안
        
        JSON 형식으로 응답해주세요.
        """
        
        ai_response = await call_openai_gpt4(prompt, system_message)
        
        # Mock 리스크 평가 (실제로는 AI 응답 파싱)
        risk_assessment = {
            "risk_level": "medium",
            "risk_score": 65,
            "risk_factors": {
                "credit_risk": "low",
                "market_risk": "medium", 
                "operational_risk": "low",
                "legal_risk": "low"
            },
            "recommendations": [
                "에스크로 서비스 이용 권장",
                "보험사 확인서 요청",
                "계약서 법적 검토"
            ],
            "approval_recommended": True,
            "processing_time": time.time() - start_time
        }
        
        logger.info(f"리스크 평가 완료: {risk_assessment['processing_time']:.2f}초")
        return {"risk_assessment": risk_assessment}
        
    except Exception as e:
        logger.error(f"리스크 평가 실패: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 추가 유틸리티 엔드포인트들

@app.get("/api/status")
async def get_service_status():
    """서비스 상태 상세 정보"""
    return {
        "server": "WellSwapHK AI Server",
        "version": "1.0.0",
        "environment": os.getenv("NODE_ENV", "development"),
        "services": {
            "supabase": "connected" if supabase else "disconnected",
            "openai": "connected" if openai_client else "disconnected",
        },
        "endpoints": [
            "/api/insurance/evaluate",
            "/api/document/analyze", 
            "/api/market/analyze",
            "/api/matching/find",
            "/api/risk/assess"
        ],
        "uptime": time.time(),
        "timestamp": datetime.now().isoformat()
    }

@app.get("/")
async def root():
    """루트 엔드포인트"""
    return {
        "message": "🚀 WellSwapHK AI Server is running!",
        "service": "Hong Kong Insurance Trading Platform",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

if __name__ == "__main__":
    import uvicorn
    
    port = int(os.getenv("PORT", 8000))
    host = os.getenv("HOST", "0.0.0.0")
    
    print(f"🚀 WellSwapHK AI Server 시작")
    print(f"📡 http://{host}:{port}")
    print(f"📚 API 문서: http://{host}:{port}/docs")
    
    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=True if os.getenv("NODE_ENV") == "development" else False,
        log_level="info"
    )
