
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


WEIGHTS = {
    "skills": 55,
    "experience": 20,
    "education": 15,
    "relevance": 10
}

EDUCATION_RANK = {
    "not_found": None,
    "higher_secondary": 1,
    "diploma": 2,
    "bachelors": 3,
    "masters": 4,
    "phd": 5
}


def calculate_text_similarity(resume_text, jd_text):
    """Calculate TF-IDF cosine similarity between resume and JD."""

    if not resume_text.strip() or not jd_text.strip():
        return 0.0

    vectorizer = TfidfVectorizer()

    try:
        vectors = vectorizer.fit_transform([resume_text, jd_text])
        similarity = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
        return float(similarity)
    except ValueError:
        return 0.0


def calculate_suitability(resume_features, jd_features,
                          resume_text, jd_text):
    """
    Calculate explainable suitability score.

    Missing information is excluded from the relevant component
    instead of being treated as a confirmed mismatch.
    """

    components = {}
    assessments = {}

    # 1. Skill matching
    required_skills = set(jd_features["required_skills"])
    candidate_skills = set(resume_features["skills"])

    if required_skills:
        matched = required_skills & candidate_skills
        skill_score = len(matched) / len(required_skills)

        components["skills"] = skill_score
        assessments["skills"] = (
            f"{len(matched)} out of {len(required_skills)} "
            "identified job skills matched."
        )

    # 2. Experience assessment
    required_exp = jd_features["experience_required"]
    candidate_exp = resume_features["experience_years"]

    if required_exp is not None:
        if candidate_exp is not None:
            if required_exp <= 0:
                exp_score = 1.0
            else:
                exp_score = min(candidate_exp / required_exp, 1.0)

            components["experience"] = exp_score

            assessments["experience"] = (
                f"Candidate states {candidate_exp} years; "
                f"job asks for {required_exp} years."
            )
        else:
            assessments["experience"] = (
                "Experience requirement identified, but candidate "
                "experience is not stated clearly."
            )

    # 3. Education assessment
    required_edu = jd_features["education_required"]
    candidate_edu = resume_features["education"]

    if required_edu != "not_found":
        required_rank = EDUCATION_RANK.get(required_edu)
        candidate_rank = EDUCATION_RANK.get(candidate_edu)

        if candidate_rank is not None and required_rank is not None:
            edu_score = 1.0 if candidate_rank >= required_rank else 0.0
            components["education"] = edu_score

            assessments["education"] = (
                f"Candidate education: {candidate_edu}; "
                f"required education: {required_edu}."
            )
        else:
            assessments["education"] = (
                "Education requirement or candidate qualification "
                "could not be established."
            )

    # 4. Text relevance
    similarity = calculate_text_similarity(resume_text, jd_text)
    components["relevance"] = similarity

    assessments["text_relevance"] = (
        f"TF-IDF cosine similarity: {similarity:.2f}"
    )

    # Renormalize weights when information is unavailable
    active_weight = sum(WEIGHTS[key] for key in components)

    if active_weight == 0:
        score = 0.0
    else:
        weighted_score = sum(
            components[key] * WEIGHTS[key]
            for key in components
        )

        score = (weighted_score / active_weight) * 100

    score = round(max(0.0, min(score, 100.0)), 2)

    if score >= 75:
        category = "Suitable"
    elif score >= 50:
        category = "Partially Suitable"
    else:
        category = "Unsuitable"

    return {
        "score": score,
        "category": category,
        "component_scores": {
            key: round(value * 100, 2)
            for key, value in components.items()
        },
        "assessments": assessments
    }
