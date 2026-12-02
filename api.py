import math
import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# 1. 初始化 FastAPI 應用程式 (必須先定義 app！)
app = FastAPI(title="兒童氣喘風險預測 API", version="1.0")

# 2. 開啟 CORS 權限
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. 首頁檢查路徑 (放在 app 定義之後)
@app.get("/")
def home():
    return {"status": "OK", "message": "兒童氣喘風險預測 API 運作中！"}

# 4. 啟動時載入訓練好的模型
bundle = joblib.load("asthma_xgb_model.pkl")
model = bundle["model"]
feature_names = bundle["feature_names"]

# 5. 定義網頁傳過來的資料格式
class PatientInput(BaseModel):
    # 01 基本資料
    age: float = Field(..., ge=0, le=120, description="年齡(歲)")
    height_cm: float = Field(..., gt=0, description="身高(cm)")
    weight_kg: float = Field(..., gt=0, description="體重(kg)")
    sex: str = Field(..., description="性別 ('male' 或 'female'，也支援 '男'/'女')")

    # 02 個人過敏史
    allergic_rhinitis: bool = False
    atopic_dermatitis: bool = False
    urticaria: bool = False

    # 03 家族遺傳史
    family_asthma: bool = False
    family_severe_allergy: bool = False

    # 04 環境與生活習慣暴露
    smoke_exposure: bool = False
    pet_exposure: bool = False
    dust_mite_exposure: bool = False
    air_pollution: bool = False

    # 05 日常呼吸道症狀
    night_morning_cough: bool = False
    wheezing: bool = False
    exercise_temp_trigger: bool = False

def prob_to_logit(p: float) -> float:
    p = max(min(p, 0.9999), 0.0001)
    return math.log(p / (1.0 - p))

def logit_to_prob(logit: float) -> float:
    return 1.0 / (1.0 + math.exp(-logit))

# 6. 建立預測接口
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

    allergy_count = sum([data.allergic_rhinitis, data.atopic_dermatitis, data.urticaria])
    if allergy_count >= 2:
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

    final_prob = logit_to_prob(logit)
    risk_percent = round(final_prob * 100, 1)

    if risk_percent >= 65.0:
        risk_level = "高風險"
    elif risk_percent >= 35.0:
        risk_level = "中度風險"
    else:
        risk_level = "正常"

    return {
        "risk_percent": risk_percent,
        "risk_level": risk_level,
        "bmi": bmi,
        "base_model_percent": round(base_prob * 100, 1)
    }
