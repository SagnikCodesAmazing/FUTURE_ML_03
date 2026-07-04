import pandas as pd
import re
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# =========================
# LOAD DATA
# =========================

df = pd.read_csv("Resume.csv")

df = df.dropna(subset=["Resume_str"])

df = df.rename(columns={
    "Resume_str": "Resume_Text"
})


# =========================
# CLEAN TEXT
# =========================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


df["Clean_Text"] = df["Resume_Text"].apply(clean_text)


# =========================
# SKILL LIST
# =========================

skills = [
    "python",
    "java",
    "c++",
    "machine learning",
    "deep learning",
    "nlp",
    "natural language processing",
    "tensorflow",
    "pytorch",
    "scikit-learn",
    "pandas",
    "numpy",
    "sql",
    "fastapi",
    "rest api",
    "docker",
    "git",
    "aws",
    "azure",
    "gcp",
    "data analysis",
    "computer vision",
    "statistics",
    "linux"
]


# =========================
# EXTRACT SKILLS
# =========================

def extract_skills(text):

    found = []

    for skill in skills:
        if skill.lower() in text:
            found.append(skill)

    return found


df["Skills"] = df["Clean_Text"].apply(extract_skills)


# =========================
# JOB DESCRIPTION
# =========================

job_description = """
We are looking for a Machine Learning Engineer.

Required skills include Python, machine learning,
deep learning, NLP, data analysis, Scikit-learn,
TensorFlow, PyTorch, Pandas, NumPy and SQL.

Experience with REST APIs, FastAPI, Git, Docker
and AWS is preferred.
"""


clean_job = clean_text(job_description)

job_skills = extract_skills(clean_job)

print("Required Skills:")
print(", ".join(job_skills))


# =========================
# LOAD MODEL
# =========================

model = SentenceTransformer("all-MiniLM-L6-v2")


# =========================
# CREATE SKILL TEXT
# =========================

df["Skill_Text"] = df["Skills"].apply(
    lambda x: " ".join(x)
)


# remove resumes with zero relevant skills

df = df[df["Skill_Text"].str.len() > 0].copy()


# =========================
# GENERATE EMBEDDINGS
# =========================

resume_embeddings = model.encode(
    df["Skill_Text"].tolist(),
    show_progress_bar=True
)

job_embedding = model.encode(
    [" ".join(job_skills)]
)


# =========================
# SIMILARITY SCORE
# =========================

scores = cosine_similarity(
    resume_embeddings,
    job_embedding
).flatten()


df["Match_Score"] = scores * 100


# =========================
# SORT CANDIDATES
# =========================

results = df.sort_values(
    by="Match_Score",
    ascending=False
).head(10)


# =========================
# DISPLAY RESULTS
# =========================

print("\n" + "=" * 60)
print("TOP 10 CANDIDATES")
print("=" * 60)


for rank, (_, row) in enumerate(results.iterrows(), 1):

    candidate_skills = set(row["Skills"])
    required_skills = set(job_skills)

    matched = candidate_skills.intersection(required_skills)

    missing = required_skills - candidate_skills


    print(f"\nRank #{rank}")

    print("Candidate ID:", row["ID"])

    print("Category:", row["Category"])

    print(
        "Match Score:",
        f"{row['Match_Score']:.2f}%"
    )

    print(
        "Matched Skills:",
        ", ".join(sorted(matched))
    )

    print(
        "Missing Skills:",
        ", ".join(sorted(missing))
    )

    print("-" * 60)


# =========================
# SAVE RESULTS
# =========================

results[
    [
        "ID",
        "Category",
        "Match_Score"
    ]
].to_csv(
    "candidate_rankings.csv",
    index=False
)

print("\nCandidate rankings saved.")