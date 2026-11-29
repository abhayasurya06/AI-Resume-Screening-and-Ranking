
import streamlit as st
import pandas as pd
import json

from src.preprocessing import extract_pdf_text
from src.predict import predict


# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="AI-Powered Resume Screening & Ranking System",
    page_icon="📄",
    layout="wide"
)


# -----------------------------------------
# HEADER
# -----------------------------------------

st.title("📄 AI-Powered Resume Screening & Ranking System")

st.markdown(
    "### AI-powered recruitment and candidate ranking"
)

st.write(
    "Upload multiple candidate resumes, enter a job description, "
    "and evaluate candidate suitability."
)

st.divider()


# -----------------------------------------
# JOB DESCRIPTION
# -----------------------------------------

st.subheader("1. Job Description")

jd_text = st.text_area(
    "Paste the complete job description here",
    height=220,
    placeholder=(
        "Example:\n"
        "Looking for a Python Developer...\n"
        "Required skills: Python, SQL, Machine Learning...\n"
        "Experience: 2 years...\n"
        "Qualification: Bachelor's degree..."
    )
)


# -----------------------------------------
# RESUME UPLOAD
# -----------------------------------------

st.subheader("2. Upload Candidate Resumes")

uploaded_files = st.file_uploader(
    "Upload multiple PDF resumes",
    type=["pdf"],
    accept_multiple_files=True
)


# Optional plain-text resume
st.subheader("Or enter one resume manually")

manual_resume = st.text_area(
    "Paste resume text (optional)",
    height=150
)


# -----------------------------------------
# PROCESS CANDIDATES
# -----------------------------------------

if st.button("Evaluate Candidates", type="primary"):

    if not jd_text.strip():
        st.error("Please enter a job description.")

    elif not uploaded_files and not manual_resume.strip():
        st.error("Please upload resumes or paste a resume.")

    else:

        candidates = []

        progress = st.progress(0)

        total_files = len(uploaded_files or [])

        if manual_resume.strip():
            total_files += 1

        completed = 0

        # Process uploaded PDFs
        for uploaded_file in uploaded_files or []:

            try:
                resume_text = extract_pdf_text(uploaded_file)

                result = predict(resume_text, jd_text)

                candidates.append({
                    "Candidate": uploaded_file.name,
                    **result
                })

            except Exception as e:
                st.warning(
                    f"Could not process {uploaded_file.name}: {e}"
                )

            completed += 1
            progress.progress(completed / total_files)

        # Process manually entered resume
        if manual_resume.strip():

            try:
                result = predict(manual_resume, jd_text)

                candidates.append({
                    "Candidate": "Manual Resume",
                    **result
                })

            except Exception as e:
                st.error(f"Manual resume processing failed: {e}")

            completed += 1
            progress.progress(completed / total_files)

        progress.empty()

        if candidates:

            # Rank by explainable score
            candidates.sort(
                key=lambda x: x["score"],
                reverse=True
            )

            st.session_state["candidates"] = candidates

            st.success(
                f"Successfully evaluated {len(candidates)} candidates."
            )

        else:
            st.error("No resumes could be evaluated.")


# -----------------------------------------
# DISPLAY RESULTS
# -----------------------------------------

if "candidates" in st.session_state:

    candidates = st.session_state["candidates"]

    st.divider()

    st.header("3. Candidate Screening Results")

    # Summary metrics
    total = len(candidates)

    suitable = sum(
        c["score_category"] == "Suitable"
        for c in candidates
    )

    partial = sum(
        c["score_category"] == "Partially Suitable"
        for c in candidates
    )

    review = sum(
        c["review_required"]
        for c in candidates
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Candidates", total)
    col2.metric("Suitable", suitable)
    col3.metric("Partially Suitable", partial)
    col4.metric("Requires Review", review)

    st.subheader("Candidate Ranking")

    # Ranking table
    table_data = []

    for rank, candidate in enumerate(candidates, start=1):

        table_data.append({
            "Rank": rank,
            "Candidate": candidate["Candidate"],
            "Score": candidate["score"],
            "Score Category": candidate["score_category"],
            "ML Prediction": candidate["ml_prediction"],
            "Matched Skills": len(candidate["matched_skills"]),
            "Missing Skills": len(candidate["missing_skills"]),
            "Review Required": (
                "Yes" if candidate["review_required"] else "No"
            )
        })

    results_df = pd.DataFrame(table_data)

    # Add an editable recruiter review column
    results_df["Recruiter Reviewed"] = False

    edited_df = st.data_editor(
        results_df,
        use_container_width=True,
        hide_index=True,
        disabled=[
            "Rank",
            "Candidate",
            "Score",
            "Score Category",
            "ML Prediction",
            "Matched Skills",
            "Missing Skills",
            "Review Required"
        ],
        column_config={
            "Review Required": st.column_config.TextColumn(
                "Human Review Needed"
            ),
            "Recruiter Reviewed": st.column_config.CheckboxColumn(
                "Mark as Reviewed",
                help="Tick after manually evaluating this candidate."
            )
        },
        key="candidate_review_editor"
    )

    # CSV export
    csv = edited_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Candidate Ranking CSV",
        data=csv,
        file_name="AI-Powered_candidate_ranking.csv",
        mime="text/csv"
    )

    # Individual candidate details
    st.divider()

    st.subheader("4. Individual Candidate Analysis")

    for rank, candidate in enumerate(candidates, start=1):

        with st.expander(
            f"Rank {rank}: {candidate['Candidate']} "
            f"— {candidate['score']}/100"
        ):

            col1, col2 = st.columns(2)

            col1.metric(
                "Suitability Score",
                f"{candidate['score']}/100"
            )

            col2.metric(
                "ML Prediction",
                candidate["ml_prediction"]
            )

            st.write(
                "**Score Category:**",
                candidate["score_category"]
            )

            if candidate["review_required"]:
                st.warning(
                    "ML prediction and explainable score disagree. "
                    "Recruiter review recommended."
                )
            else:
                st.success("Both prediction methods agree.")

            st.write("**Matched Skills**")
            st.write(
                ", ".join(candidate["matched_skills"])
                if candidate["matched_skills"]
                else "No matched skills identified."
            )

            st.write("**Skills Not Found in Resume**")
            st.write(
                ", ".join(candidate["missing_skills"])
                if candidate["missing_skills"]
                else "No missing skills identified."
            )

            st.write("**Experience Assessment**")
            st.write(candidate["experience_assessment"])

            st.write("**Education Assessment**")
            st.write(candidate["education_assessment"])

            st.write("**Component Scores**")

            component_df = pd.DataFrame(
                list(candidate["component_scores"].items()),
                columns=["Component", "Score (%)"]
            )

            st.dataframe(
                component_df,
                use_container_width=True,
                hide_index=True
            )

            st.write("**Explanation**")

            for explanation in candidate["explanation"]:
                st.write("- " + explanation)

            with st.expander("View complete prediction JSON"):
                st.json(candidate)

