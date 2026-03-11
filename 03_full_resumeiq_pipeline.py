"""
Day 1 - Step 3: Full ResumeIQ Pipeline
=======================================
1. Parse resume
2. Score against Job Description
3. Interactive Q&A with memory
"""

import os
from dotenv import load_dotenv
from typing import List

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_community.document_loaders import PyPDFLoader

from pydantic import BaseModel, Field


# ------------------------------------------------------------------
# Load API key
# ------------------------------------------------------------------

load_dotenv()
os.environ.get("GROQ_API_KEY")

# ------------------------------------------------------------------
# Initialize LLM
# ------------------------------------------------------------------

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

# ------------------------------------------------------------------
# Resume Schema
# ------------------------------------------------------------------

class ResumeProfile(BaseModel):
    name: str = Field(description="Candidate full name")
    skills: List[str] = Field(description="Technical skills")
    experience_years: int = Field(description="Total experience in years")
    education: str = Field(description="Highest education")

parser = PydanticOutputParser(pydantic_object=ResumeProfile)

# ------------------------------------------------------------------
# Step 1 — Load Resume
# ------------------------------------------------------------------

PDF_PATH = "Day 1- ResumeIQ Agent/resume.pdf"

try:
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()
    resume_text = "\n".join(d.page_content for d in docs)

except Exception:
    resume_text = """
    Alex Johnson | alex@example.com
    Backend Engineer with 4 years experience.
    Skills: Python, FastAPI, PostgreSQL, Docker, Kubernetes, AWS, Redis, Git
    Education: B.S. Computer Science, State University 2020
    """

# ------------------------------------------------------------------
# Step 1 — Resume Parsing
# ------------------------------------------------------------------

resume_prompt = ChatPromptTemplate.from_template(
"""
Extract structured resume information.

{format_instructions}

Resume:
{text}
"""
).partial(format_instructions=parser.get_format_instructions())

resume_chain = resume_prompt | llm | parser

profile = resume_chain.invoke({"text": resume_text})

print("=" * 55)
print(f"Candidate : {profile.name}")
print(f"Skills    : {', '.join(profile.skills)}")
print(f"Experience: {profile.experience_years} year(s)")
print(f"Education : {profile.education}")
print("=" * 55)

# ------------------------------------------------------------------
# Step 2 — JD Scoring
# ------------------------------------------------------------------

job_description = """
We are looking for a Senior Python Developer with:
- 3+ years FastAPI or Django
- Strong PostgreSQL and Redis
- Docker and Kubernetes
- AWS or GCP cloud
- CI/CD pipelines
"""

jd_prompt = ChatPromptTemplate.from_template("""
Job Description:
{jd}

Candidate Profile:
{profile}

Provide:
1. Match Score (0-100)
2. Matching skills
3. Missing skills
4. Top 3 improvement suggestions
""")

scoring_chain = jd_prompt | llm | StrOutputParser()

print("\n=== JD Match Analysis ===\n")

scores = scoring_chain.invoke({
    "jd": job_description,
    "profile": str(profile)
})

print(scores)

# ------------------------------------------------------------------
# Step 3 — Interactive Resume Chat
# ------------------------------------------------------------------

qa_prompt = ChatPromptTemplate.from_template("""
You are an AI recruiter assistant.

Resume Profile:
{profile}

Job Description:
{jd}

Previous Analysis:
{analysis}

Conversation History:
{history}

Human Question:
{question}

AI Answer:
""")

qa_chain = qa_prompt | llm | StrOutputParser()

print("\n=== Interactive Resume Chat (type 'exit') ===\n")

history = ""

while True:

    question = input("Ask about the resume: ").strip()

    if question.lower() in ["exit", "quit"]:
        print("Goodbye!")
        break

    response = qa_chain.invoke({
        "question": question,
        "profile": str(profile),
        "jd": job_description,
        "analysis": scores,
        "history": history
    })

    print("\nAssistant:", response, "\n")

    history += f"\nHuman: {question}\nAI: {response}"