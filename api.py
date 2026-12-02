import os
import re
import math
import joblib
import pandas as pd
import xgboost as xgb
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from google import genai
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="兒童氣喘風險預測 API (NSCH + XAI + AI衛教)", version="3.4")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"status": "OK", "message": "兒童氣喘風險預測 API v3.4 運作中！"}

bundle = joblib.load("asthma_xgb_model.pkl")
model = bundle["model"]
feature_names = bundle["feature_names"]

gemini_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
gemini_client = genai.Client(api_key=gemini_key) if gemini_key else None
WORKING_MODEL = None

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

def get_xgb_contribs(xgb_clf, input_df: pd.DataFrame) -> dict:
    try:
        dmat = xgb.DMatrix(input_df)
        try:
            iter_range = (0, xgb_clf.best_iteration + 1)
            contribs = xgb_clf.get_booster().predict(dmat, pred_contribs=True, iteration_range=iter_range)[0]
        except Exception:
            contribs = xgb_clf.get_booster().predict(dmat, pred_contribs=True)[0]
        return {col: float(contribs[i]) for i, col in enumerate(input_df.columns)}
    except Exception:
        return {col: 0.0 for col in input_df.columns}

def _invoke_gemini(model_name: str, prompt: str) -> str:
    response = gemini_client.models.generate_content(model=model_name, contents=prompt)
    return (response.text or "").strip()

def _run_with_timeout(model_name: str, prompt: str, timeout_sec: int = 15) -> str:
    ex = ThreadPoolExecutor(max_workers=1)
    future = ex.submit(_invoke_gemini, model_name, prompt)
    try:
        return future.result(timeout=timeout_sec)
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

def call_gemini_safely(prompt: str) -> tuple[str, str]:
    global WORKING_MODEL
    if not gemini_client:
        return "", "尚未設定 GEMINI_API_KEY"

    errors = []
    if WORKING_MODEL:
        try:
            text = _run_with_timeout(WORKING_MODEL, prompt, timeout_sec=25)
            if text:
                return text, ""
        except Exception as e:
            errors.append(f"{WORKING_MODEL}=>{type(e).__name__}:{str(e)[:80]}")
            WORKING_MODEL = None

    discovered = []
    try:
        for m in gemini_client.models.list():
            name = getattr(m, "name", "") or ""
            low = name.lower()
            actions = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
            if ("gemini" in low or "gemma" in low) and not any(bad in low for bad in ["image", "tts", "audio", "embedding", "veo", "imagen", "robotics", "live", "computer-use", "deep-research", "2.0", "2.5"]):
                if not actions or any("generatecontent" in str(a).lower() for a in actions):
                    discovered.append(name.replace("models/", ""))
    except Exception as e:
        errors.append(f"list_models=>{type(e).__name__}:{str(e)[:80]}")

    def model_priority(name: str):
        low = name.lower()
        is_gemini = 0 if "gemini" in low else 1
        is_flash = 0 if "flash" in low else 1
        is_preview = 1 if ("preview" in low or "exp" in low or "omni" in low) else 0
        m_ver = re.search(r"(?:gemini|gemma)-(\d+(?:\.\d+)?)", low)
        ver = float(m_ver.group(1)) if m_ver else 0.0
        is_lite = 1 if "lite" in low else 0
        return (is_gemini, is_flash, is_preview, -ver, is_lite, low)

    discovered.sort(key=model_priority)
    if not discovered:
        discovered = ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash"]

    for model_name in discovered[:8]:
        try:
            text = _run_with_timeout(model_name, prompt, timeout_sec=18)
            if text:
                WORKING_MODEL = model_name
                return text, ""
        except FuturesTimeoutError:
            errors.append(f"{model_name}=>Timeout(18s)")
        except Exception as e:
            errors.append(f"{model_name}=>{type(e).__name__}:{str(e)[:80]}")

    return "", f"候選={discovered[:6]} | 錯誤={errors[-1] if errors else '無回應'}"
    
@app.get("/check_ai")
def check_ai():
    if not gemini_client:
        return {"ok": False, "error": "未設定 GEMINI_API_KEY"}
    text, err = call_gemini_safely("請用繁體中文回覆：連線測試成功")
    return {"ok": bool(text), "working_model": WORKING_MODEL, "reply": text, "error": err}

def build_clinical_reference(age: float, risk_level: str, data: PatientInput) -> dict:
    has_red_flag = data.wheezing or data.night_morning_cough or data.exercise_temp_trigger
    recommend_eval = (risk_level in ["高風險", "中度風險"]) or has_red_flag

    if risk_level == "高風險":
        urgency = "建議儘早安排小兒過敏氣喘科門診進行專業評估"
    elif risk_level == "中度風險" or has_red_flag:
        urgency = "建議安排小兒科或過敏免疫科門診進一步追蹤評估"
    else:
        urgency = "目前風險屬常規範圍，維持日常觀察並於一般健兒門診例行追蹤即可"

    symptoms_to_watch = [
        "夜間或清晨反覆出現乾咳、甚至咳醒",
        "呼吸時出現高音調喘鳴聲（wheezing）或呼吸急促",
        "運動後、大笑哭鬧或接觸冷空氣後出現胸悶、咳嗽不適"
    ]

    assessments = ["完整個人過敏史、家族異位性體質與環境暴露問診"]
    if age < 5:
        assessments.append("幼童可由醫師評估是否進行脈衝震盪肺功能（IOS）以測量呼吸道阻力")
    else:
        assessments.append("可評估安排標準肺功能檢查（Spirometry，如 FEV1、FEV1/FVC）或支氣管擴張試驗")
    if data.allergic_rhinitis or data.atopic_dermatitis or data.urticaria or data.family_severe_allergy:
        assessments.append("視臨床需要評估血清總 IgE、特異性過敏原檢測或血液嗜酸性白血球計數")

    follow_up = "建議記錄咳嗽或喘鳴發作的時間點、頻率及可能誘發物，並減少環境刺激暴露；"
    follow_up += "建議於 2 至 4 週內攜帶紀錄回診評估。" if recommend_eval else "若未來出現反覆夜咳或喘鳴，請提早就醫。"

    return {
        "recommend_medical_evaluation": recommend_eval,
        "evaluation_urgency": urgency,
        "symptoms_to_watch": symptoms_to_watch,
        "recommended_assessments": assessments,
        "follow_up_direction": follow_up,
        "disclaimer": "以上風險因子分析與建議僅供臨床參考與健康篩檢輔助，不應由 AI 直接替醫師下診斷或決定治療。"
    }

def generate_ai_explanation(age, sex_label, bmi, risk_percent, risk_level, primary_risks, protective_list, clinical_ref):
    risk_text = "、".join([f"{r['factor']}(影響{r['relative_impact_percent']}%)" for r in primary_risks]) or "無明顯陽性風險因子"
    prot_text = "、".join([p['factor'] for p in protective_list]) or "無顯著保護因子"

    prompt = f"""
你是一位專業、溫和的台灣兒科氣喘衛教助理。請根據以下 AI 模型與個別因子貢獻度分析，用淺顯易懂的繁體中文撰寫家長衛教報告（約 280~350 字，務必嚴格按照以下五個標題分段輸出）：

【個案評估數據】
- 年齡：{age} 歲 / 性別：{sex_label} / BMI：{bmi}
- AI 模型評估氣喘風險指數：{risk_percent}%（風險等級：{risk_level}）
- 主要風險因子與相對影響：{risk_text}
- 保護傾向因子：{prot_text}
- 醫療評估建議：{clinical_ref['evaluation_urgency']}

【請依序輸出以下 5 段】
1. 【風險結果白話說明】：用白話解釋 {risk_percent}%（{risk_level}）代表什麼，不可更改數字。
2. 【個案風險因子整理】：點出這位兒童值得家長與醫師留意的風險因子與保護因子。
3. 【家長需要注意的症狀】：提醒家長日常觀察哪些呼吸道警訊（如夜咳、喘鳴、運動誘發不適）。
4. 【日常環境與暴露注意事項】：針對本個案勾選之環境或過敏狀況，提供具體居家照護方向。
5. 【後續就醫及追蹤提醒】：說明是否建議安排專業醫療評估與後續追蹤方向，並明確註明「本報告僅供健康篩檢與臨床參考，不應由 AI 直接取代醫師診斷或決定治療」。
"""
    text, err = call_gemini_safely(prompt)
    if text:
        return text
    return f"目前評估為「{risk_level}」（風險指數 {risk_percent}%），{clinical_ref['evaluation_urgency']}。（AI 暫時忙碌，{err[:280]}）"

@app.post("/predict")
def predict_asthma_risk(data: PatientInput):
    is_female = 1 if data.sex.lower() in ["female", "f", "女", "2"] else 0
    sex_label = "女" if is_female == 1 else "男"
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
    shap_dict = get_xgb_contribs(model, input_df)

    height_m = data.height_cm / 100.0
    bmi = round(data.weight_kg / (height_m ** 2), 1)
    logit = prob_to_logit(base_prob)

    allergy_count = sum([data.allergic_rhinitis, data.atopic_dermatitis, data.urticaria])
    multi_allergy_bonus = 0.35 if allergy_count >= 2 else 0.0
    bmi_bonus = 0.25 if bmi >= 24 else 0.0

    logit += multi_allergy_bonus + bmi_bonus
    if data.family_asthma: logit += 0.65
    if data.family_severe_allergy: logit += 0.35
    if data.pet_exposure: logit += 0.20
    if data.dust_mite_exposure: logit += 0.30
    if data.wheezing: logit += 1.10
    if data.night_morning_cough: logit += 0.70
    if data.exercise_temp_trigger: logit += 0.65

    risk_percent = round(logit_to_prob(logit) * 100, 1)
    risk_level = "高風險" if risk_percent >= 65.0 else ("中度風險" if risk_percent >= 35.0 else "正常")

    raw_factors = []
    raw_factors.append(("兒童年齡", shap_dict.get("age", 0.0), True))
    raw_factors.append((f"生理性別 ({sex_label})", shap_dict.get("is_female", 0.0), True))

    allergy_total_contrib = shap_dict.get("has_allergy_history", 0.0) + shap_dict.get("has_allergy_current", 0.0) + multi_allergy_bonus
    if allergy_count > 0:
        per_allergy = allergy_total_contrib / allergy_count
        if data.allergic_rhinitis: raw_factors.append(("過敏性鼻炎", per_allergy, True))
        if data.atopic_dermatitis: raw_factors.append(("異位性皮膚炎", per_allergy, True))
        if data.urticaria: raw_factors.append(("蕁麻疹", per_allergy, True))
    else:
        raw_factors.append(("無個人過敏史", allergy_total_contrib, False))

    smoke_contrib = shap_dict.get("smoke_household", 0.0) + shap_dict.get("smoke_indoor", 0.0)
    raw_factors.append(("二手菸/三手菸暴露" if data.smoke_exposure else "無二手菸/三手菸暴露", smoke_contrib, data.smoke_exposure))

    air_contrib = shap_dict.get("air_pollution_proxy", 0.0)
    raw_factors.append(("空氣污染暴露" if data.air_pollution else "無明顯空氣污染暴露", air_contrib, data.air_pollution))

    if bmi >= 24:
        raw_factors.append((f"BMI 偏高 ({bmi})", bmi_bonus, True))
    if data.family_asthma:
        raw_factors.append(("家族氣喘病史", 0.65, True))
    if data.family_severe_allergy:
        raw_factors.append(("家族嚴重過敏病史", 0.35, True))
    if data.pet_exposure:
        raw_factors.append(("寵物接觸", 0.20, True))
    if data.dust_mite_exposure:
        raw_factors.append(("塵蟎暴露", 0.30, True))
    if data.wheezing:
        raw_factors.append(("呼吸喘鳴聲", 1.10, True))
    if data.night_morning_cough:
        raw_factors.append(("夜間或清晨咳嗽", 0.70, True))
    if data.exercise_temp_trigger:
        raw_factors.append(("運動或溫差誘發不適", 0.65, True))

    total_abs = sum(abs(c) for _, c, _ in raw_factors) or 1.0
    primary_risks, protective_list, factor_table = [], [], []

    for name, contrib, is_flagged in raw_factors:
        rel_pct = round(abs(contrib) / total_abs * 100, 1)
        if contrib > 0.02 or (is_flagged and contrib >= 0):
            status = "有相關風險訊號"
            direction = "風險因子"
            item = {"factor": name, "status": status, "direction": direction, "shap_log_odds": round(contrib, 3), "relative_impact_percent": rel_pct}
            if is_flagged or contrib > 0.02:
                primary_risks.append(item)
        elif contrib < -0.02:
            status = "無相關風險訊號（保護傾向）"
            direction = "保護因子"
            item = {"factor": name, "status": status, "direction": direction, "shap_log_odds": round(contrib, 3), "relative_impact_percent": rel_pct}
            protective_list.append(item)
        else:
            status = "影響屬中性"
            direction = "中性因子"

        factor_table.append({
            "factor": name,
            "analysis_result": status,
            "impact_direction": "增加風險" if direction == "風險因子" else ("降低風險" if direction == "保護因子" else "中性"),
            "relative_impact_percent": rel_pct
        })

    primary_risks.sort(key=lambda x: x["shap_log_odds"], reverse=True)
    protective_list.sort(key=lambda x: x["shap_log_odds"])

    top_names = [x["factor"] for x in primary_risks[:4]]
    if top_names:
        case_summary = f"本個案（{data.age}歲，{sex_label}）的主要風險訊號集中在「{'、'.join(top_names)}」，建議醫師於門診時優先針對上述過敏、環境或呼吸道症狀做進一步確認。"
    else:
        case_summary = f"本個案（{data.age}歲，{sex_label}）目前未見明顯正向風險訊號，多項特徵呈現保護或中性傾向，建議維持良好居家環境並常規觀察即可。"

    clinical_ref = build_clinical_reference(data.age, risk_level, data)
    ai_explanation = generate_ai_explanation(
        data.age, sex_label, bmi, risk_percent, risk_level,
        primary_risks, protective_list, clinical_ref
    )

    return {
        "risk_percent": risk_percent,
        "risk_level": risk_level,
        "bmi": bmi,
        "base_model_percent": round(base_prob * 100, 1),
        "risk_factor_analysis": {
            "primary_risk_factors": primary_risks,
            "protective_factors": protective_list,
            "factor_table": factor_table,
            "case_summary": case_summary
        },
        "clinical_reference": clinical_ref,
        "ai_explanation": ai_explanation
    }
