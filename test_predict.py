
import json

from src.predict import predict


resume = """
Python Developer

Education: B.E. Computer Science

Experience: 2 years

Skills:
Python, Java, SQL, React, Node.js,
Machine Learning, Docker, Git

Built a machine learning project using Python.
"""

job_description = """
Python Developer

Required skills:
Python, SQL, Machine Learning, C++.

Experience: 3 years.

Qualification: Bachelor's degree.
"""

result = predict(resume, job_description)

print("\nAI-Powered RESUME SCREENING RESULT")
print("=" * 45)

print(json.dumps(result, indent=4))

print("\nJSON SERIALIZATION TEST:")
print(json.dumps(result))

