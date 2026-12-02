import math
import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

@app.get("/")
def home():
    return {"status": "OK", "message": "兒童氣喘風險預測 API 運作中！"}

# 1. 初始化 FastAPI 應用程式
app = FastAPI(title="兒童氣喘風險預測 API", version="1.0")

# 2. 開啟 CORS 權限（非常重要！沒開的話，你的 HTML 網頁會被瀏覽器擋住連不上 API）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # 測試階段允許所有網頁來源連線
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. 啟動時載入訓練好的模型
bundle = joblib.load("asthma_xgb_model.pkl")
model = bundle["model"]
feature_names = bundle["feature_names"]

# 4. 定義網頁傳過來的資料格式 (嚴格對應你的 01~05 欄位)
class PatientInput(BaseModel):
    # 01 基本資料
    age: float = Field(..., ge=0, le=120, description="年齡(歲)")
    height_cm: float = Field(..., gt=0, description="身高(cm)")
    weight_kg: float = Field(..., gt=0, description="體重(kg)")
    sex: str = Field(..., description="性別 ('male' 或 'female'，也支援 '男'/'女')")

    # 02 個人過敏史 (勾選題: true / false)
    allergic_rhinitis: bool = False    # 過敏性鼻炎
    atopic_dermatitis: bool = False    # 異位性皮膚炎
    urticaria: bool = False            # 蕁麻疹

    # 03 家族遺傳史
    family_asthma: bool = False        # 直系親屬有氣喘
    family_severe_allergy: bool = False # 直系親屬有嚴重過敏病史

    # 04 環境與生活習慣暴露
    smoke_exposure: bool = False       # 二手菸/三手菸暴露
    pet_exposure: bool = False         # 寵物接觸
    dust_mite_exposure: bool = False   # 塵蟎暴露
    air_pollution: bool = False        # 空氣污染暴露

    # 05 日常呼吸道症狀
    night_morning_cough: bool = False  # 夜間或清晨咳嗽
    wheezing: bool = False             # 呼吸喘鳴聲
    exercise_temp_trigger: bool = False # 運動或溫差誘發不適

def prob_to_logit(p: float) -> float:
    p = max(min(p, 0.9999), 0.0001)
    return math.log(p / (1.0 - p))

def logit_to_prob(logit: float) -> float:
    return 1.0 / (1.0 + math.exp(-logit))

# 5. 建立預測接口 (網址路徑為 /predict)
@app.post("/predict")
def predict_asthma_risk(data: PatientInput):
    # --- A. 整理送進 XGBoost 的 7 個特徵 ---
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

    # 取得 XGBoost 算出的基礎機率 (0.0 ~ 1.0)
    base_prob = float(model.predict_proba(input_df)[0][1])

    # --- B. 計算 BMI 與非 NSCH 臨床特徵校準 (Log-odds 空間平滑加權) ---
    # 註：以下權重為補償 NSCH 資料集缺少家族史/症狀/環境細節之啟發式臨床校準值
    height_m = data.height_cm / 100.0
    bmi = round(data.weight_kg / (height_m ** 2), 1)

    logit = prob_to_logit(base_prob)

    # 若有多重過敏共病，給予額外加成
    allergy_count = sum([data.allergic_rhinitis, data.atopic_dermatitis, data.urticaria])
    if allergy_count >= 2:
        logit += 0.35

    # 01 BMI 過重風險 (幼童/青少年通用簡易門檻示範，可依衛福部年齡別BMI對照表細調)
    if bmi >= 24:
        logit += 0.25

    # 03 家族遺傳史
    if data.family_asthma:
        logit += 0.65
    if data.family_severe_allergy:
        logit += 0.35

    # 04 其餘環境暴露
    if data.pet_exposure:
        logit += 0.20
    if data.dust_mite_exposure:
        logit += 0.30

    # 05 日常呼吸道症狀 (臨床高度警訊)
    if data.wheezing:
        logit += 1.10
    if data.night_morning_cough:
        logit += 0.70
    if data.exercise_temp_trigger:
        logit += 0.65

    # 轉回最終 0% ~ 100% 風險機率
    final_prob = logit_to_prob(logit)
    risk_percent = round(final_prob * 100, 1)

    # --- C. 決定風險等級 (門檻可依需求調整) ---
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