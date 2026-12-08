import os
import re
import math
import time
import joblib
import pandas as pd
import xgboost as xgb
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Optional
from google import genai
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="兒童氣喘風險預測 API (NSCH 全選填版)", version="4.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"status": "OK", "message": "兒童氣喘風險預測 API v4.1 (全欄位皆可選填) 運作中！"}

bundle = joblib.load("asthma_xgb_model.pkl")
model = bundle["model"]
feature_names = bundle["feature_names"]

gemini_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
gemini_client = genai.Client(api_key=gemini_key) if gemini_key else None
WORKING_MODEL = None

class PatientInput(BaseModel):
    # 所有欄位皆為選填 (允許 null / 不傳)
    age: Optional[float] = None
    height_cm: Optional[float] = None
    weight_kg: Optional[float] = None
    sex: Optional[str] = None

    allergic_rhinitis: Optional[bool] = None
    atopic_dermatitis: Optional[bool] = None
    urticaria: Optional[bool] = None

    family_asthma: Optional[bool] = None
    family_severe_allergy: Optional[bool] = None

    smoke_exposure: Optional[bool] = None
    pet_exposure: Optional[bool] = None
    dust_mite_exposure: Optional[bool] = None
    air_pollution: Optional[bool] = None

    night_morning_cough: Optional[bool] = None
    wheezing: Optional[bool] = None
    exercise_temp_trigger: Optional[bool] = None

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

def _run_with_timeout(model_name: str, prompt: str, timeout_sec: int = 20) -> str:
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
    base_candidates = [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-3.1-flash-lite",
        "gemma-4-31b-it",
    ]
    if WORKING_MODEL and WORKING_MODEL in base_candidates:
        ordered = [WORKING_MODEL] + [m for m in base_candidates if m != WORKING_MODEL]
    else:
        ordered = base_candidates

    retry_plan = [
        (ordered[0], 20, 0.0),
        (ordered[0], 20, 1.5),
    ] + [(m, 18, 0.5) for m in ordered[1:]]

    for model_name, timeout_sec, wait_sec in retry_plan:
        if wait_sec > 0:
            time.sleep(wait_sec)
        try:
            text = _run_with_timeout(model_name, prompt, timeout_sec=timeout_sec)
            if text:
                WORKING_MODEL = model_name
                return text, ""
            errors.append(f"{model_name}=>Empty")
        except FuturesTimeoutError:
            errors.append(f"{model_name}=>Timeout({timeout_sec}s)")
        except Exception as e:
            errors.append(f"{model_name}=>{type(e).__name__}:{str(e)[:60]}")

    return "", " | ".join(errors)

@app.get("/check_ai")
def check_ai():
    if not gemini_client:
        return {"ok": False, "error": "未設定 GEMINI_API_KEY"}
    text, err = call_gemini_safely("請用繁體中文回覆：連線測試成功")
    return {"ok": bool(text), "working_model": WORKING_MODEL, "reply": text, "error": err}

def build_clinical_reference(age: Optional[float], risk_level: str, data: PatientInput) -> dict:
    has_red_flag = (data.wheezing is True) or (data.night_morning_cough is True) or (data.exercise_temp_trigger is True)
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
    if age is not None and age < 5:
        assessments.append("幼童可由醫師評估是否進行脈衝震盪肺功能（IOS）以測量呼吸道阻力")
    elif age is not None:
        assessments.append("可評估安排標準肺功能檢查（Spirometry，如 FEV1、FEV1/FVC）或支氣管擴張試驗")
    else:
        assessments.append("可依兒童實際年齡由醫師評估肺功能檢查（5歲以上Spirometry；5歲以下可評估IOS）")

    if data.allergic_rhinitis is True or data.atopic_dermatitis is True or data.urticaria is True or data.family_severe_allergy is True:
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

def generate_ai_explanation(age_disp, sex_label, bmi_disp, risk_percent, risk_level, primary_risks, protective_list, clinical_ref):
    risk_text = "、".join([f"{r['factor']}(影響{r['relative_impact_percent']}%)" for r in primary_risks]) or "無明顯陽性風險因子"
    prot_text = "、".join([p['factor'] for p in protective_list]) or "無顯著保護因子"

    prompt = f"""
你是一位專業、溫和的台灣兒科氣喘衛教助理。請根據以下 AI 模型與個別因子貢獻度分析，用淺顯易懂的繁體中文撰寫家長衛教報告（約 280~350 字，務必嚴格按照以下五個標題分段輸出）：

【個案評估數據】
- 年齡：{age_disp} / 性別：{sex_label} / BMI：{bmi_disp}
- AI 模型評估氣喘風險指數：{risk_percent}%（風險等級：{risk_level}）
- 主要風險因子與相對影響：{risk_text}
- 保護傾向因子：{prot_text}
- 醫療評估建議：{clinical_ref['evaluation_urgency']}

【請依序輸出以下 5 段】
1. 【風險結果白話說明】：用白話解釋 {risk_percent}%（{risk_level}）代表什麼，不可更改數字。
2. 【個案風險因子整理】：點出這位兒童值得家長與醫師留意的風險因子與保護因子（未提供資料的項目勿自行臆測）。
3. 【家長需要注意的症狀】：提醒家長日常觀察哪些呼吸道警訊（如夜咳、喘鳴、運動誘發不適）。
4. 【日常環境與暴露注意事項】：針對本個案勾選之環境或過敏狀況，提供具體居家照護方向。
5. 【後續就醫及追蹤提醒】：說明是否建議安排專業醫療評估與後續追蹤方向，並明確註明「本報告僅供健康篩檢與臨床參考，不應由 AI 直接取代醫師診斷或決定治療」。
"""
    text, err = call_gemini_safely(prompt)
    if text:
        return text
    return f"目前評估為「{risk_level}」（風險指數 {risk_percent}%），{clinical_ref['evaluation_urgency']}。（AI 暫時忙碌，{err[:240]}）"

@app.post("/predict")
def predict_asthma_risk(data: PatientInput):
    nan_val = float("nan")

    # 處理年齡 (允許未填)
    age_val = float(data.age) if (data.age is not None and 0 <= data.age <= 120) else nan_val
    age_disp = f"{data.age} 歲" if not math.isnan(age_val) else "未提供"

    # 處理性別 (允許未填)
    sex_str = (data.sex or "").strip().lower()
    if sex_str in ["female", "f", "女", "2", "0"]:
        is_female = 1.0
        sex_label = "女"
    elif sex_str in ["male", "m", "男", "1"]:
        is_female = 0.0
        sex_label = "男"
    else:
        is_female = nan_val
        sex_label = "未提供"

    # 處理身高體重與 BMI (允許未填)
    if data.height_cm is not None and data.weight_kg is not None and data.height_cm > 0 and data.weight_kg > 0:
        bmi = round(data.weight_kg / ((data.height_cm / 100.0) ** 2), 1)
        bmi_disp = str(bmi)
    else:
        bmi = None
        bmi_disp = "未提供"

    # 處理過敏史 (允許全未填)
    allergy_inputs = [data.allergic_rhinitis, data.atopic_dermatitis, data.urticaria]
    if any(v is True for v in allergy_inputs):
        has_any_allergy = 1.0
    elif all(v is False for v in allergy_inputs):
        has_any_allergy = 0.0
    else:
        has_any_allergy = nan_val

    has_smoke = 1.0 if data.smoke_exposure is True else (0.0 if data.smoke_exposure is False else nan_val)
    has_air = 1.0 if data.air_pollution is True else (0.0 if data.air_pollution is False else nan_val)

    input_df = pd.DataFrame([{
        "age": age_val,
        "is_female": is_female,
        "has_allergy_history": has_any_allergy,
        "has_allergy_current": has_any_allergy,
        "smoke_household": has_smoke,
        "smoke_indoor": has_smoke,
        "air_pollution_proxy": has_air,
    }])[feature_names].astype(float)

    base_prob = float(model.predict_proba(input_df)[0][1])
    shap_dict = get_xgb_contribs(model, input_df)
    logit = prob_to_logit(base_prob)

    allergy_count = sum(1 for v in allergy_inputs if v is True)
    multi_allergy_bonus = 0.35 if allergy_count >= 2 else 0.0
    bmi_bonus = 0.25 if (bmi is not None and bmi >= 24) else 0.0

    logit += multi_allergy_bonus + bmi_bonus
    if data.family_asthma is True: logit += 0.65
    if data.family_severe_allergy is True: logit += 0.35
    if data.pet_exposure is True: logit += 0.20
    if data.dust_mite_exposure is True: logit += 0.30
    if data.wheezing is True: logit += 1.10
    if data.night_morning_cough is True: logit += 0.70
    if data.exercise_temp_trigger is True: logit += 0.65

    risk_percent = round(logit_to_prob(logit) * 100, 1)
    risk_level = "高風險" if risk_percent >= 65.0 else ("中度風險" if risk_percent >= 35.0 else "正常")

    raw_factors = []
    if not math.isnan(age_val):
        raw_factors.append(("兒童年齡", shap_dict.get("age", 0.0), True, True))
    else:
        raw_factors.append(("兒童年齡", 0.0, False, False))

    if not math.isnan(is_female):
        raw_factors.append((f"生理性別 ({sex_label})", shap_dict.get("is_female", 0.0), True, True))
    else:
        raw_factors.append(("生理性別", 0.0, False, False))

    allergy_total_contrib = shap_dict.get("has_allergy_history", 0.0) + shap_dict.get("has_allergy_current", 0.0) + multi_allergy_bonus
    if allergy_count > 0:
        per_allergy = allergy_total_contrib / allergy_count
        if data.allergic_rhinitis is True: raw_factors.append(("過敏性鼻炎", per_allergy, True, True))
        if data.atopic_dermatitis is True: raw_factors.append(("異位性皮膚炎", per_allergy, True, True))
        if data.urticaria is True: raw_factors.append(("蕁麻疹", per_allergy, True, True))
    elif has_any_allergy == 0.0:
        raw_factors.append(("無個人過敏史", allergy_total_contrib, False, True))
    else:
        raw_factors.append(("個人過敏史", 0.0, False, False))

    smoke_contrib = shap_dict.get("smoke_household", 0.0) + shap_dict.get("smoke_indoor", 0.0)
    if data.smoke_exposure is None:
        raw_factors.append(("二手菸/三手菸暴露", 0.0, False, False))
    else:
        raw_factors.append(("二手菸/三手菸暴露" if data.smoke_exposure else "無二手菸/三手菸暴露", smoke_contrib, data.smoke_exposure, True))

    air_contrib = shap_dict.get("air_pollution_proxy", 0.0)
    if data.air_pollution is None:
        raw_factors.append(("空氣污染暴露", 0.0, False, False))
    else:
        raw_factors.append(("空氣污染暴露" if data.air_pollution else "無明顯空氣污染暴露", air_contrib, data.air_pollution, True))

    if bmi is not None and bmi >= 24:
        raw_factors.append((f"BMI 偏高 ({bmi})", bmi_bonus, True, True))
    if data.family_asthma is True: raw_factors.append(("家族氣喘病史", 0.65, True, True))
    if data.family_severe_allergy is True: raw_factors.append(("家族嚴重過敏病史", 0.35, True, True))
    if data.pet_exposure is True: raw_factors.append(("寵物接觸", 0.20, True, True))
    if data.dust_mite_exposure is True: raw_factors.append(("塵蟎暴露", 0.30, True, True))
    if data.wheezing is True: raw_factors.append(("呼吸喘鳴聲", 1.10, True, True))
    if data.night_morning_cough is True: raw_factors.append(("夜間或清晨咳嗽", 0.70, True, True))
    if data.exercise_temp_trigger is True: raw_factors.append(("運動或溫差誘發不適", 0.65, True, True))

    total_abs = sum(abs(c) for _, c, _, prov in raw_factors if prov) or 1.0
    primary_risks, protective_list, factor_table = [], [], []

    for name, contrib, is_flagged, provided in raw_factors:
        if not provided:
            factor_table.append({
                "factor": name,
                "analysis_result": "未填寫（以模型缺失值處理）",
                "impact_direction": "未提供",
                "relative_impact_percent": 0.0
            })
            continue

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
        case_summary = f"本個案（年齡：{age_disp}，性別：{sex_label}）的主要風險訊號集中在「{'、'.join(top_names)}」，建議醫師於門診時優先針對上述過敏、環境或呼吸道症狀做進一步確認。"
    else:
        case_summary = f"本個案（年齡：{age_disp}，性別：{sex_label}）目前未見明顯正向風險訊號，建議維持良好居家環境並常規觀察即可。"

    clinical_ref = build_clinical_reference(data.age, risk_level, data)
    ai_explanation = generate_ai_explanation(
        age_disp, sex_label, bmi_disp, risk_percent, risk_level,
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
