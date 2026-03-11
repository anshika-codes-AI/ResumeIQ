import streamlit as st
import os
from dotenv import load_dotenv
from typing import List

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_community.document_loaders import PyPDFLoader

from pydantic import BaseModel, Field

load_dotenv()

# -----------------------------
# Page Config
# -----------------------------

st.set_page_config(
    page_title="ResumeIQ AI Recruiter",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 ResumeIQ - AI Recruiter Assistant")

# -----------------------------
# Initialize LLM
# -----------------------------

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

# -----------------------------
# Resume Schema
# -----------------------------

class ResumeProfile(BaseModel):
    name: str
    skills: List[str]
    experience_years: int
    education: str

parser = PydanticOutputParser(pydantic_object=ResumeProfile)

# -----------------------------
# Sidebar Upload
# -----------------------------

st.sidebar.header("Upload Resume")

uploaded_file = st.sidebar.file_uploader(
    "Upload PDF Resume",
    type=["pdf"]
)

job_description = st.sidebar.text_area(
    "Paste Job Description",
    height=200
)

# -----------------------------
# Process Resume
# -----------------------------

if uploaded_file and job_description:

    with open("temp_resume.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())

    loader = PyPDFLoader("temp_resume.pdf")
    docs = loader.load()
    resume_text = "\n".join(d.page_content for d in docs)

    # Resume Parsing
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

    # Display Profile
    st.subheader("📄 Candidate Profile")

    col1, col2 = st.columns(2)

    col1.metric("Name", profile.name)
    col1.metric("Experience", f"{profile.experience_years} years")

    col2.metric("Education", profile.education)
    col2.write("**Skills:**")
    col2.write(", ".join(profile.skills))

    # -----------------------------
    # JD Matching
    # -----------------------------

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

    scores = scoring_chain.invoke({
        "jd": job_description,
        "profile": str(profile)
    })

    st.subheader("📊 JD Match Analysis")

    st.write(scores)

    # -----------------------------
    # Chat with Resume
    # -----------------------------

    st.subheader("💬 Ask the AI Recruiter")

    if "history" not in st.session_state:
        st.session_state.history = ""

    question = st.text_input("Ask a question about the candidate")

    if st.button("Ask AI"):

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

        response = qa_chain.invoke({
            "question": question,
            "profile": str(profile),
            "jd": job_description,
            "analysis": scores,
            "history": st.session_state.history
        })

        st.session_state.history += f"\nHuman: {question}\nAI: {response}"

        st.success(response)

else:
    st.info("Upload a resume and add a job description to begin.")