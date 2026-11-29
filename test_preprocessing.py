
from src.preprocessing import (
    process_resume_text,
    process_job_description
)

resume = """
Python Developer
Skills: Python, C++, Java, SQL, React, Node.js
Experience: 2 years
"""

job_description = """
Looking for a Python Developer.
Required skills: Python, SQL, Machine Learning and C++.
"""

processed_resume = process_resume_text(resume)
processed_jd = process_job_description(job_description)

print("PROCESSED RESUME:")
print(processed_resume)

print("\nPROCESSED JOB DESCRIPTION:")
print(processed_jd)
