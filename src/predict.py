import pandas as pd
import joblib
from pathlib import Path

from src.preprocessing import (
    process_resume_text,
    process_job_description
)

from src.features import (
    extract_resume_features,
    extract_jd_features,
    compare_features,
    EDUCATION_LEVELS
)

from src.scoring import (
    calculate_suitability,
    calculate_text_similarity,
    EDUCATION_RANK
)


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.joblib"

# Load trained model
saved_model = joblib.load(MODEL_PATH)

ml_model = saved_model["model"]
MODEL_FEATURES = saved_model["features"]
MODEL_NAME = saved_model["model_name"]


def predict(resume, job_description):
    """
    Evaluate one resume against one job description.
    Returns a JSON-serializable dictionary.
    """

    # 1. Preprocessing
    clean_resume = process_resume_text(resume)
    clean_jd = process_job_description(job_description)

    # 2. Feature extraction
    resume_features = extract_resume_features(clean_resume)
    jd_features = extract_jd_features(clean_jd)

    # 3. Compare candidate and job requirements
    comparison = compare_features(
        resume_features,
        jd_features
    )

    # 4. Calculate explainable suitability score
    scoring_result = calculate_suitability(
        resume_features,
        jd_features,
        clean_resume,
        clean_jd
    )

    # 5. Prepare ML model features

    required_skills = set(jd_features["required_skills"])
    matched_skills = set(comparison["matched_skills"])

    if required_skills:
        skill_ratio = len(matched_skills) / len(required_skills)
    else:
        skill_ratio = 0.0

    candidate_exp = resume_features["experience_years"]
    required_exp = jd_features["experience_required"]

    experience_known = int(
        candidate_exp is not None and required_exp is not None
    )

    if experience_known:
        if required_exp > 0:
            experience_ratio = candidate_exp / required_exp
        else:
            experience_ratio = 1.0
    else:
        experience_ratio = -1.0

    candidate_edu = resume_features["education"]
    required_edu = jd_features["education_required"]

    education_known = int(
        candidate_edu != "not_found"
        and required_edu != "not_found"
    )

    if education_known:
        education_match = int(
            EDUCATION_RANK[candidate_edu]
            >= EDUCATION_RANK[required_edu]
        )
    else:
        education_match = -1

    text_similarity = calculate_text_similarity(
        clean_resume,
        clean_jd
    )

    model_input = pd.DataFrame([{
        "skill_match_ratio": skill_ratio,
        "experience_ratio": experience_ratio,
        "education_match": education_match,
        "text_similarity": text_similarity,
        "experience_known": experience_known,
        "education_known": education_known
    }], columns=MODEL_FEATURES)

    # 6. ML prediction
    ml_prediction = str(
        ml_model.predict(model_input)[0]
    )

    # 7. Experience assessment
    if required_exp is None:
        experience_status = "Requirement not specified"
    elif candidate_exp is None:
        experience_status = "Not found in resume"
    elif candidate_exp >= required_exp:
        experience_status = "Meets requirement"
    else:
        experience_status = "Below stated requirement"

    # 8. Education assessment
    if required_edu == "not_found":
        education_status = "Requirement not specified"
    elif candidate_edu == "not_found":
        education_status = "Not found in resume"
    elif EDUCATION_RANK[candidate_edu] >= EDUCATION_RANK[required_edu]:
        education_status = "Meets requirement"
    else:
        education_status = "Below stated requirement"

    # 9. Explanation
    explanations = []

    if comparison["matched_skills"]:
        explanations.append(
            "Matched skills: "
            + ", ".join(comparison["matched_skills"])
        )

    if comparison["missing_skills"]:
        explanations.append(
            "Skills not found in resume: "
            + ", ".join(comparison["missing_skills"])
        )

    explanations.append(
        f"Experience assessment: {experience_status}"
    )

    explanations.append(
        f"Education assessment: {education_status}"
    )

    explanations.append(
        f"ML model prediction: {ml_prediction}"
    )

    
    # Calculate category disagreement before returning the result
    category_order = {
        "Unsuitable": 0,
        "Partially Suitable": 1,
        "Suitable": 2
    }

    score_category = scoring_result["category"]

    category_difference = abs(
        category_order[score_category]
        - category_order[ml_prediction]
    )

    # Flag only major disagreements (two category levels apart)
    review_required = category_difference == 2
    missing_required_evidence = (
        experience_status == "Not found in resume"
        or education_status == "Not found in resume"
    )

    review_required = (
        review_required or missing_required_evidence
    )
    return {
        "score": scoring_result["score"],
        "score_category": score_category,
        "ml_prediction": ml_prediction,
        "model_name": MODEL_NAME,
        "prediction_agreement": category_difference == 0,
        "category_difference": category_difference,
        "review_required": review_required,
        "matched_skills": comparison["matched_skills"],
        "missing_skills": comparison["missing_skills"],
        "experience_assessment": experience_status,
        "education_assessment": education_status,
        "candidate_features": resume_features,
        "job_requirements": jd_features,
        "component_scores": scoring_result["component_scores"],
        "assessments": scoring_result["assessments"],
        "explanation": explanations
    }
