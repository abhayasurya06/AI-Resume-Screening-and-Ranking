# AI-Powered Resume Screening & Ranking System
An intelligent, machine learning-powered recruitment assistant that evaluates and ranks multiple candidate resumes against a given job description.
The system extracts relevant information from resumes, identifies skill matches and gaps, evaluates experience and educational qualifications, and generates a suitability score to help recruiters shortlist candidates more efficiently.

## Project Overview
Recruiters often receive a large number of resumes for a single job opening. Manually reviewing every application can be time-consuming and inconsistent.
This project addresses that challenge by building an automated resume screening and ranking system.
A recruiter provides one job description and uploads multiple candidate resumes. The system evaluates each candidate, assigns a suitability score out of 100, classifies the candidate, and ranks all candidates based on their scores.

## 🖥️ Application Screenshots

### 1. Resume Screening Interface
Recruiters can enter a job description and upload multiple candidate resumes for evaluation.
![Resume Screening Interface](screenshots/app-interface.png)

### 2. Candidate Ranking & Screening Results
The application displays ranked candidates, suitability scores, matched skills, missing skills and human review indicators.
![Candidate Ranking Results](screenshots/-%20candidate-ranking.png)

**Key objectives:**
- Automate initial resume screening.
- Identify relevant and missing skills.
- Evaluate experience and educational qualifications.
- Compare candidates against job-specific requirements.
- Generate explainable suitability scores.
- Rank candidates to support recruiter decision-making.

## ✨ Key Features

- **Multiple Resume Upload:** Upload multiple candidate resumes in PDF format.
- **Job Description Analysis:** Extract required skills, experience and educational qualifications from a job description.
- **Resume Parsing:** Extract and preprocess text from PDF resumes.
- **Skill Matching:** Identify matched and missing skills using skill extraction and alias mapping.
- **Experience Assessment:** Compare candidate experience with job requirements.
- **Education Assessment:** Evaluate educational qualification relevance.
- **ML-Based Classification:** Predict candidate suitability using a trained machine learning model.
- **Candidate Ranking:** Rank candidates in descending order of suitability scores.
- **Explainable Results:** Display component scores, matched skills, missing skills and assessment explanations.
- **Human Review Support:** Flag significant disagreements between the scoring system and ML prediction for manual review.
- **CSV Export:** Download candidate ranking results for further analysis.

## 🏗️ System Architecture

The application follows a modular machine learning pipeline.

```text
             JOB DESCRIPTION
                    |
                    v
             JD Preprocessing
                    |
                    v
          Extract Job Requirements
                    |
                    |
                    v
          +---------------------+
          |                     |
          v                     v
     Resume PDF 1          Resume PDF N
          |                     |
          v                     v
     Text Extraction       Text Extraction
          |                     |
          v                     v
     Text Cleaning         Text Cleaning
          |                     |
          v                     v
     Feature Extraction    Feature Extraction
          |                     |
          +----------+----------+
                     |
                     v
             Feature Comparison
                     |
                     v
             Feature Engineering
                     |
            +--------+--------+
            |                 |
            v                 v
       Rule-Based          ML Model
        Scoring           Prediction
            |                 |
            +--------+--------+
                     |
                     v
             Suitability Score
                     |
                     v
             Candidate Ranking
                     |
                     v
          Recruiter Review & Export
```
### Feature Engineering

The model uses the following features:

| Feature | Description |
|---|---|
| Skill Match Ratio | Proportion of job-related skills matched by the candidate |
| Experience Ratio | Candidate experience relative to required experience |
| Education Match | Whether the candidate's qualification matches the requirement |
| Text Similarity | TF-IDF cosine similarity between resume and job description |
| Experience Known | Indicates whether experience information is available |
| Education Known | Indicates whether education information is available |

### Candidate Scoring
The initial scoring system uses the following weighted components:

| Component | Weight |
|---|---:|
| Skill Match | 55% |
| Experience Match | 20% |
| Education Match | 15% |
| Text Relevance | 10% |
| **Total** | **100%** |

The system renormalizes the active weights when evidence is unavailable.

### Suitability Classification

| Score | Classification |
|---|---|
| 75–100 | Suitable |
| 50–74.99 | Partially Suitable |
| Below 50 | Unsuitable |

The weighted scoring system provides an interpretable suitability score, while the trained ML model independently predicts a suitability category.
These scores represent job-description matching, not the probability of hiring success.

## 📊 Model Comparison & Evaluation
Three machine learning models were evaluated using a synthetic dataset containing 2,000 generated samples.
The dataset was divided into training and testing sets using an 80:20 split with stratified sampling.

### Experimental Results

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 96.00% | 94.12% | 96.61% | 95.11% |
| Random Forest | 94.75% | 95.43% | 92.16% | 93.58% |
| SVM | 93.25% | 90.53% | 92.90% | 91.40% |

**Selected Model: Logistic Regression**
Logistic Regression achieved the highest macro F1-score among the three evaluated models and was selected as the best-performing model for this experimental setup.

**Important evaluation note:** The training dataset and labels are synthetically generated using the project's scoring rubric. Therefore, these results measure how well the models learn the generated labeling rules. They do not establish 96% accuracy on real-world recruitment decisions.


## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend / UI | Streamlit |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Text Processing | TF-IDF, Cosine Similarity |
| PDF Extraction | pdfplumber |
| Data Visualization | Matplotlib, Seaborn |
| Model Persistence | Joblib |
| Version Control | Git, GitHub |

## 📁 Project Structure

```text
AI-Powered-Resume-Screening-and-Ranking-System/
│
├── app.py
├── requirements.txt
├── README.md
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── scoring.py
│   ├── predict.py
│   └── train_models.py
│
├── data/
│   ├── raw/
│   └── processed/
│       └── synthetic_resume_jd.csv
│
├── models/
│   └── best_model.joblib
│
├── reports/
│   ├── confusion_matrix.png
│   ├── error_analysis.md
│   ├── experiment_log.json
│   ├── model_comparison.csv
│   └── model_comparison.md
│
├── screenshots/
│   ├── app-interface.png
│   └── candidate-ranking.png
│
├── test_preprocessing.py
├── test_features.py
└── test_predict.py
```

## ⚙️ Installation & Setup

### Prerequisites

- Python 3.11 or later
- Git
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/abhayasurya06/AI-Powered-Resume-Screening-and-Ranking-System.git
```

### 2. Navigate to the Project Directory

```bash
cd AI-Powered-Resume-Screening-and-Ranking-System
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Run the Application

```bash
python -m streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

## 🧪 Running Tests

Run the following commands to verify the core modules:

```bash
python test_preprocessing.py
python test_features.py
python test_predict.py
```

## 📌 How to Use the Application

1. Launch the Streamlit application.
2. Enter or paste the complete job description.
3. Upload multiple candidate resumes in PDF format.
4. Click **Evaluate Candidates**.
5. Review the candidate ranking and suitability scores.
6. Expand individual candidate results to inspect matched skills, missing skills and assessment details.
7. Download the candidate ranking as a CSV file.

**Developed as part of the CampusPe AI/ML Internship Assignment.**
