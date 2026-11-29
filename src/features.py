
import re


# Skill dictionary with common aliases
SKILL_ALIASES = {
    "python": ["python"],
    "java": ["java"],
    "cpp": ["cpp", "c++"],
    "c": [" c ", "c programming"],
    "csharp": ["csharp", "c#"],
    "javascript": ["javascript", "js"],
    "typescript": ["typescript"],
    "sql": ["sql", "mysql", "postgresql", "sqlite"],
    "mongodb": ["mongodb", "mongo db"],
    "react": ["react", "reactjs"],
    "nodejs": ["nodejs", "node.js"],
    "express": ["express", "expressjs"],
    "html": ["html"],
    "css": ["css"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning"],
    "artificial intelligence": ["artificial intelligence", "ai"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "tensorflow": ["tensorflow"],
    "pytorch": ["pytorch"],
    "xgboost": ["xgboost"],
    "data analysis": ["data analysis", "data analytics"],
    "power bi": ["power bi"],
    "tableau": ["tableau"],
    "aws": ["aws", "amazon web services"],
    "azure": ["azure", "microsoft azure"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "git": ["git", "github"],
    "linux": ["linux"],
    "rest api": ["rest api", "restful api"],
    "fastapi": ["fastapi"],
    "django": ["django"],
    "flask": ["flask"],
    "spring boot": ["spring boot"],
    "apache kafka": ["apache kafka", "kafka"],
    "apache spark": ["apache spark", "spark"],
    "communication": ["communication skills"],
    "problem solving": ["problem solving"],
}


EDUCATION_LEVELS = {
    "phd": ["phd", "doctorate", "doctoral"],
    "masters": [
        "master's", "masters", "m.tech", "m.e.",
        "mba", "msc", "m.sc"
    ],
    "bachelors": [
        "bachelor", "b.e.", "b.tech", "btech",
        "b.sc", "bca", "bachelor of"
    ],
    "diploma": ["diploma"],
    "higher_secondary": [
        "12th", "higher secondary", "puc", "intermediate"
    ]
}


def contains_term(text, term):
    """Check for a term without matching inside unrelated words."""
    pattern = r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])"
    return re.search(pattern, text, re.IGNORECASE) is not None


def extract_skills(text):
    """Extract known skills from cleaned or raw text."""
    text = text.lower()
    found_skills = []

    for skill, aliases in SKILL_ALIASES.items():
        for alias in aliases:
            if contains_term(text, alias):
                found_skills.append(skill)
                break

    return sorted(set(found_skills))


def extract_experience(text):
    """
    Extract explicitly stated experience duration.

    Returns the maximum matching duration as a simple estimate.
    It does not calculate employment dates.
    """
    text = text.lower()

    patterns = [
        r"(\d+(?:\.\d+)?)\s*\+?\s*years?",
        r"(\d+(?:\.\d+)?)\s*\+?\s*yrs?"
    ]

    values = []

    for pattern in patterns:
        matches = re.findall(pattern, text)
        values.extend(float(value) for value in matches)

    if not values:
        return None

    return max(values)


def extract_education(text):
    """Identify the highest education level explicitly mentioned."""
    text = text.lower()

    priority = ["phd", "masters", "bachelors",
                "diploma", "higher_secondary"]

    for level in priority:
        for term in EDUCATION_LEVELS[level]:
            if contains_term(text, term):
                return level

    return "not_found"


def extract_resume_features(text):
    """Extract structured features from a resume."""

    return {
        "skills": extract_skills(text),
        "experience_years": extract_experience(text),
        "education": extract_education(text)
    }


def extract_jd_features(text):
    """
    Extract skills and basic experience/education requirements
    from a job description.
    """

    skills = extract_skills(text)

    # Simple baseline: all detected JD skills are requirements.
    # Preferred/mandatory distinction will be improved later.
    experience = extract_experience(text)
    education = extract_education(text)

    return {
        "required_skills": skills,
        "experience_required": experience,
        "education_required": education
    }


def compare_features(resume_features, jd_features):
    """Compare candidate features against job requirements."""

    candidate_skills = set(resume_features["skills"])
    required_skills = set(jd_features["required_skills"])

    matched = sorted(candidate_skills & required_skills)
    missing = sorted(required_skills - candidate_skills)

    return {
        "matched_skills": matched,
        "missing_skills": missing,
        "candidate_experience": resume_features["experience_years"],
        "required_experience": jd_features["experience_required"],
        "candidate_education": resume_features["education"],
        "required_education": jd_features["education_required"]
    }
