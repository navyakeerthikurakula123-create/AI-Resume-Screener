

# 🤖 AI Resume Screener

This project uses AI to find the best Resume for a Job.
It uses Python, TF-IDF and Cosine Similarity.

## How it works?
1. Job Description ni teesukuntundi
2. Resumes anni chaduvutundi
3. TF-IDF tho words ni numbers ga marustundi
4. Cosine Similarity tho Match % calculate chestundi
5. Highest % unna candidate ni select chestundi

## Code

```python
# AI RESUME SCREENER - By Navya Keerthi

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

job_description = """We are looking for a Python Developer with skills in Python, Machine Learning, Data Analysis, SQL and Communication."""

resume1 = """I am a Python Developer. I know Python, Machine Learning, SQL and Data Analysis."""
resume2 = """I am a Graphic Designer. I know Photoshop, Illustrator and Video Editing."""
resume3 = """I know Python, Data Analysis and Communication. I am interested in Machine Learning."""

resumes = [resume1, resume2, resume3]
names = ["Priya", "Rahul", "Sneha"]

documents = [job_description] + resumes
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(documents)

scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

print("--- AI RESUME SCREENER RESULT ---")
for name, score in zip(names, scores):
    print(f"{name} : {round(score*100, 2)}% Match")

best = names[list(scores).index(max(scores))]
print(f"\nBest Candidate Selected: {best}")
