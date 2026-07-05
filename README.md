# Resume Screening & Candidate Ranking System

An NLP-based Resume Screening and Candidate Ranking System that evaluates resumes against a given job description and ranks candidates based on their skill relevance.

The system uses Sentence Transformers to generate semantic embeddings and Cosine Similarity to calculate the match between candidate skills and job requirements. It also identifies matched and missing skills for each candidate.

---

## Project Overview

Recruiters often receive hundreds of resumes for a single job opening. Manually reviewing every resume can be time-consuming and inconsistent.

This project automates the initial screening process by:

- Processing resume text
- Extracting relevant skills
- Understanding job requirements
- Comparing candidate skills with job requirements
- Calculating semantic similarity scores
- Ranking candidates based on role relevance
- Identifying matched skills
- Highlighting missing skills

The system is designed as a decision-support tool that can assist recruiters in identifying potentially relevant candidates more efficiently.

---

## Features

- Resume text preprocessing and cleaning
- Automated skill extraction
- Job description skill extraction
- Semantic text embeddings
- Resume-to-job similarity scoring
- Candidate ranking
- Matched skill identification
- Missing skill identification
- Top candidate selection
- CSV export of candidate rankings

---

## Technologies Used

- Python
- Pandas
- Sentence Transformers
- Scikit-learn
- Regular Expressions

---

## Machine Learning Approach

The project uses the Sentence Transformer model:

```text
all-MiniLM-L6-v2
```

Instead of comparing entire resumes directly with the job description, the system first extracts relevant skills from both the resumes and the job description.

The extracted skills are converted into semantic embeddings using Sentence Transformers.

Cosine Similarity is then calculated between:

```text
Candidate Skill Embedding
            ↓
     Cosine Similarity
            ↑
Job Requirement Embedding
```

The resulting similarity score is converted into a percentage and used to rank candidates.

---

## Workflow

```text
Resume Dataset
      │
      ▼
Text Cleaning
      │
      ▼
Skill Extraction
      │
      ▼
Sentence Transformer Embeddings
      │
      ▼
Cosine Similarity
      │
      ▼
Match Score Calculation
      │
      ▼
Candidate Ranking
      │
      ├── Matched Skills
      │
      └── Missing Skills
      │
      ▼
CSV Output
```

---

## Dataset

The dataset contains resume information with the following fields:

```text
ID
Resume_str
Resume_html
Category
```

The system uses the `Resume_str` field as the main resume text and the `Category` field for displaying the candidate's professional category.

The dataset contains resumes from multiple professional domains, allowing the system to evaluate candidates from diverse backgrounds.

---

## Skill Extraction

The system searches resumes and job descriptions for relevant technical skills such as:

- Python
- Java
- C++
- Machine Learning
- Deep Learning
- NLP
- Natural Language Processing
- TensorFlow
- PyTorch
- Scikit-learn
- NumPy
- Pandas
- SQL
- FastAPI
- REST APIs
- Docker
- Git
- AWS
- Azure
- GCP
- Data Analysis
- Computer Vision
- Statistics
- Linux

The extracted skills are used to create a focused semantic representation of each candidate.

---

## Candidate Ranking

Each candidate receives a match score based on Cosine Similarity between the candidate's extracted skills and the skills required by the job description.

Candidates are sorted in descending order:

```text
Highest Match Score
        ↓
Candidate 1
Candidate 2
Candidate 3
...
Candidate 10
```

For each shortlisted candidate, the system displays:

- Candidate ID
- Resume Category
- Match Score
- Matched Skills
- Missing Skills

---




---



---

## Requirements

The main Python packages required are:

```text
pandas
numpy
sentence-transformers
scikit-learn
```
---

## Running the Project

Run the main Python file:

```bash
python model.py
```

The program will:

1. Load the resume dataset.
2. Clean and preprocess resume text.
3. Extract skills from each resume.
4. Extract skills from the job description.
5. Generate semantic embeddings.
6. Calculate similarity scores.
7. Rank candidates.
8. Display the top candidates.
9. Identify matched and missing skills.
10. Save the rankings to a CSV file.

```

The ranked results are also exported to:

```text
candidate_rankings.csv
```

---

## Applications

This type of system can be used as the foundation for:

- Recruitment platforms
- Applicant Tracking Systems
- HR analytics tools
- Candidate recommendation systems
- Resume screening platforms
- Skill gap analysis tools
- Internal employee-role matching systems

---

## Limitations

The current implementation uses a predefined skill vocabulary for skill extraction. Skills outside the defined list may not be detected.

The match score represents similarity between extracted candidate skills and job requirements. It should be treated as a decision-support signal rather than a definitive hiring decision.

Factors such as work experience quality, education, project complexity, communication ability, certifications, and interview performance are outside the scope of the current system.

---

## Conclusion

This project demonstrates how Natural Language Processing and semantic embeddings can be applied to resume screening and candidate ranking.

By combining skill extraction, Sentence Transformer embeddings, and Cosine Similarity, the system provides an explainable way to compare candidate skills with job requirements, rank candidates, and identify skill gaps.

---

## Author

**Sagnik Banerjee**

Machine Learning Project
