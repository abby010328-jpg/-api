import os
import math
import joblib
import pandas as pd
from google import genai
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# 1. 初始化 FastAPI
app = FastAPI(title="兒童氣喘風險預測 API (NSCH + AI衛教)", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"status": "OK", "message": "兒童氣喘風險預測 API (含 AI 衛教) 運作中！"}

# 2. 載入 XGBoost 模型與 Gemini Client
bundle = joblib.load("asthma_xgb_model.pkl")
model = bundle["model"]
feature_names = bundle["feature_names"]

gemini_key = os.environ.get("GEMINI_API_KEY")
gemini_client = genai.Client(api_key=gemini_key) if gemini_key else None

class PatientInput(BaseModel):
    age: float = Field(..., ge=0, le=120)
    height_cm: float = Field(..., gt=0)
    weight_kg: float = Field(..., gt=0)
    sex: str

    allergic_rhinitis: bool = False
    atopic_dermatitis: bool = False
    urticaria: bool = False

    family_asthma: bool = False
    family_severe_allergy: bool = False

    smoke_exposure: bool = False
    pet_exposure: bool = False
    dust_mite_exposure: bool = False
    air_pollution: bool = False

    night_morning_cough: bool = False
    wheezing: bool = False
    exercise_temp_trigger: bool = False

def prob_to_logit(p: float) -> float:
    p = max(min(p, 0.9999), 0.0001)
    return math.log(p / (1.0 - p))

def logit_to_prob(logit: float) -> float:
    return 1.0 / (1.0 + math.exp(-logit))

def generate_ai_explanation(age, sex, bmi, risk_percent, risk_level, active_factors):
    if not gemini_client:
        return "（尚未設定 GEMINI_API_KEY，僅顯示模型風險分數與分級。）"

    factors_text = "、".join(active_factors) if active_factors else "目前無明顯勾選之風險因子"

    prompt = f"""
你是一位親切、專業的台灣兒科氣喘衛教助理。請根據以下 AI 模型評估結果，用淺顯易懂的繁體中文向家長說明（字數約 180~250 字，條列重點，語氣溫和勿過度恐嚇）：

【兒童資料與評估結果】
- 年齡：{age} 歲 / 性別：{sex} / BMI：{bmi}
- AI 模型評估氣喘風險指數：{risk_percent}%（風險等級：{risk_level}）
- 系統偵測到的風險因子：{factors_text}

【請輸出內容】
1. 簡短說明這個風險等級代表什麼意義（請忠實引用 {risk_percent}%，不可自行更改數字）。
2. 針對上述偵測到的風險因子，說明對呼吸道的影響（若無則鼓勵持續維持良好生活環境）。
3. 給予 2 點具體可行的日常居家照護或就醫觀察建議。
4. 結尾附上一句簡短提醒：本評估僅供健康篩檢參考，不能取代專業醫師診斷。
"""
    try:
        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return (response.text or "").strip() or f"評估為「{risk_level}」（{risk_percent}%），建議持續觀察呼吸道狀況。"
    except Exception:
        return f"目前評估為「{risk_level}」（風險指數 {risk_percent}%），建議留意兒童呼吸道症狀並視需要諮詢小兒科醫師。（AI 詳細文字解說暫時忙碌中）"

@app.post("/predict")
def predict_asthma_risk(data: PatientInput):
    is_female = 1 if data.sex.lower() in ["female", "f", "女", "2"] else 0
    has_any_allergy = 1 if (data.allergic_rhinitis or data.atopic_dermatitis or data.urticaria) else 0
    has_smoke = 1 if data.smoke_exposure else 0
    has_air_pollution = 1 if data.air_pollution else 0

    input_df = pd.DataFrame([{
        "age": data.age,
        "is_female": is_female,
        "has_allergy_history": has_any_allergy,
        "has_allergy_current": has_any_allergy,
        "smoke_household": has_smoke,
        "smoke_indoor": has_smoke,
        "air_pollution_proxy": has_air_pollution,
    }])[feature_names]

    base_prob = float(model.predict_proba(input_df)[0][1])
    height_m = data.height_cm / 100.0
    bmi = round(data.weight_kg / (height_m ** 2), 1)
    logit = prob_to_logit(base_prob)

    if sum([data.allergic_rhinitis, data.atopic_dermatitis, data.urticaria]) >= 2:
        logit += 0.35
    if bmi >= 24:
        logit += 0.25
    if data.family_asthma:
        logit += 0.65
    if data.family_severe_allergy:
        logit += 0.35
    if data.pet_exposure:
        logit += 0.20
    if data.dust_mite_exposure:
        logit += 0.30
    if data.wheezing:
        logit += 1.10
    if data.night_morning_cough:
        logit += 0.70
    if data.exercise_temp_trigger:
        logit += 0.65

    risk_percent = round(logit_to_prob(logit) * 100, 1)
    risk_level = "高風險" if risk_percent >= 65.0 else ("中度風險" if risk_percent >= 35.0 else "正常")

    # 整理有勾選的風險因子給 AI 衛教解說使用
    active_factors = []
    if data.allergic_rhinitis: active_factors.append("過敏性鼻炎")
    if data.atopic_dermatitis: active_factors.append("異位性皮膚炎")
    if data.urticaria: active_factors.append("蕁麻疹")
    if data.family_asthma: active_factors.append("直系親屬有氣喘")
    if data.family_severe_allergy: active_factors.append("直系親屬有嚴重過敏病史")
    if data.smoke_exposure: active_factors.append("二手菸/三手菸暴露")
    if data.pet_exposure: active_factors.append("寵物接觸")
    if data.dust_mite_exposure: active_factors.append("塵蟎暴露")
    if data.air_pollution: active_factors.append("空氣污染暴露")
    if data.wheezing: active_factors.append("呼吸喘鳴聲")
    if data.night_morning_cough: active_factors.append("夜間或清晨咳嗽")
    if data.exercise_temp_trigger: active_factors.append("運動或溫差誘發不適")
    if bmi >= 24: active_factors.append(f"BMI 偏高 ({bmi})")

    sex_label = "女" if is_female == 1 else "男"
    ai_explanation = generate_ai_explanation(
        data.age, sex_label, bmi, risk_percent, risk_level, active_factors
    )

    return {
        "risk_percent": risk_percent,
        "risk_level": risk_level,
        "bmi": bmi,
        "base_model_percent": round(base_prob * 100, 1),
        "ai_explanation": ai_explanation
    }
