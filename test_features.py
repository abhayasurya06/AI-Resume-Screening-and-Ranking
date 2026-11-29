
from src.preprocessing import (
    process_resume_text,
    process_job_description
)

from src.features import (
    extract_resume_features,
    extract_jd_features,
    compare_features
)


resume = """
Python Developer

Education: B.E. Computer Science

Experience: 2 years

Skills:
Python, Java, SQL, React, Node.js,
Machine Learning, Docker, Git
"""

jd = """
Looking for a Python Developer.

Required skills:
Python, SQL, Machine Learning, C++.

Experience: 3 years.

Qualification: Bachelor's degree.
"""

processed_resume = process_resume_text(resume)
processed_jd = process_job_description(jd)

resume_features = extract_resume_features(processed_resume)
jd_features = extract_jd_features(processed_jd)

comparison = compare_features(resume_features, jd_features)

print("\nRESUME FEATURES")
print(resume_features)

print("\nJOB DESCRIPTION FEATURES")
print(jd_features)

print("\nCOMPARISON")
print(comparison)
