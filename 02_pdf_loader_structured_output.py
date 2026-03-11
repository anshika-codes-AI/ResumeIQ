"""
Day 1 - Step 2: PDF Loader + Structured Output
===============================================
Load a real resume PDF and parse it into a structured Python object
using Pydantic and LangChain's output parsers.
"""

from langchain_groq import ChatGroq 
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import List

from dotenv import load_dotenv
import os

load_dotenv()
os.environ.get("GROQ_API_KEY") 
# ------------------------------------------------------------------
# 1. Define the structured output schema with Pydantic
# ------------------------------------------------------------------
class ResumeProfile(BaseModel):
    name: str = Field(description="Candidate's full name")
    email: str = Field(description="Candidate's email address", default="")
    skills: List[str] = Field(description="Technical skills listed in the resume")
    experience_years: int = Field(description="Total years of professional experience")
    education: str = Field(description="Highest education level and institution")
    current_role: str = Field(description="Most recent or current job title", default="")

# ------------------------------------------------------------------
# 2. Load a PDF resume
# ------------------------------------------------------------------
# Replace "resume.pdf" with the actual path to your PDF file
PDF_PATH = "Day 1- ResumeIQ Agent/resume.pdf"

try:
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()
    resume_text = "\n".join([d.page_content for d in docs])
    print(f"Loaded {len(docs)} page(s) from PDF.\n")
except FileNotFoundError:
    print(f"'{PDF_PATH}' not found — using sample text instead.\n")
    resume_text = """
    ANSHIKA PUNASE

AI/ML-focused B. Tech (AIML) student and published researcher with expertise in Deep Learning, Large Language Models, and agentic AI systems. Published paper on Legislative and AI-Driven Reforms in Indian Judiciary. Currently conducting cutting-edge research across three critical domains: Legal Tech (structured document generation), Agriculture (AI-powered soil analysis), and Accessibility (real-time sign language translation). Demonstrated leadership as President of ACM Student Chapter with proven ability to translate complex AI concepts into impactful, production-ready solutions.
PUBLISHED RESEARCH
Comprehensive Review of Legislative and AI-Driven Reforms in The Bharat Judiciary
  Published research paper analyzing India's evolving judicial system through the lens of legislative changes and AI integration. Explores implications of transitioning to BNS/BNSS frameworks and opportunities for AI-driven judicial modernization.
ONGOING RESEARCH (3 PROJECTS)
Actively contributing to peer-reviewed research across multiple domains:
Structured Legal Document Generation in India: A Model-Agnostic Wrapper Approach (Legal Tech)
  • Building domain-adaptive NLP pipeline for automated legal document generation aligned with Indian legal frameworks (BNS/BNSS)
  • Developing model-agnostic wrapper architecture enabling seamless integration with multiple LLM backends
  • Focus on generalization and scalability for post-IPC legal transition challenges
  • Collaborating on VidhikDastaavej project
KrishiMitra: Hybrid Multi-Modal AI for Visual Soil Health & Crop Intelligence (Agriculture)
  • Designing multi-modal fusion architecture combining visual and sensor data for comprehensive soil analysis
  • Implementing deep learning models for automated soil health metrics extraction from imagery
  • Creating intelligent recommendation engine for precision agriculture and sustainable crop selection
  • Addressing real-world agricultural challenges through AI-driven decision support
Real-Time Indian Sign Language to Text Converter (Accessibility)
  • Developing real-time computer vision system for Indian Sign Language recognition and text translation
  • Implementing state-of-the-art deep learning architecture with comparative analysis against VL-JEPA
  • Applying efficient training techniques including knowledge distillation for edge device deployment
  • Creating accessibility solution addressing critical communication barriers for deaf and hard-of-hearing communities
EDUCATION
B.Tech (Artificial Intelligence & Machine Learning) – IIST Indore | 2023–2027 | CGPA: 8.5
CBSE Class XII – St. Thomas Academy, Dewas | 2023 | 86%
CORE TECHNICAL SKILLS
Languages & Frameworks: Python, C/C++, Django, Flask, FastAPI
AI/ML Domains: Deep Learning, Large Language Models (LLMs), Agentic Systems, RAG, Computer Vision, NLP
Data & Infrastructure: Data Preprocessing, Feature Engineering, Google Cloud Platform (GCP), Git/GitHub
FEATURED PROJECTS
Bhartiya Nyay AI – LegalTech Assistant (Ongoing)
  Building intelligent AI-driven legal assistant aligned with India's new BNS/BNSS frameworks. MVP workflows designed for post-IPC legal transition. Enabling Indian advocates with AI-powered drafting and legal research capabilities.
Agentic Email Alert System
  Designed custom agentic workflow for intelligent email monitoring and automated prioritization. Implements real-time critical alert triggering and context-aware decision logic.
Virtual Gesture-Controlled Mouse System
  Real-time computer vision-based gesture recognition enabling cursor control and mouse actions. Implements low-latency hand tracking with click/double-click automation.
Verdant Guard – AI-Powered Leaf Disease Detection
  ML-based computer vision system for automated plant leaf disease identification from image inputs. Full pipeline: data preprocessing, model training, and real-time inference for agricultural applications.
LEADERSHIP & IMPACT
President – IIST ACM Student Chapter: Spearheading technical community growth and organizing college-level hackathons and research symposiums
Hackathon Leadership: Led multiple student teams in competitive AI/ML hackathons with focus on real-world problem solving
Research Advocate: Core organizer for technical events and research presentation forums promoting academic excellence
CERTIFICATIONS 
NPTEL – Deep Learning Specialization
NPTEL – Large Language Models
Google Cloud Skill Boost (ML & Data Engineering)
Python for Data Science – Virtual Labs
    """

# ------------------------------------------------------------------
# 3. Build the parsing chain
# ------------------------------------------------------------------
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
parser = PydanticOutputParser(pydantic_object=ResumeProfile)

prompt = ChatPromptTemplate.from_template(
    "Extract resume information and return as valid JSON.\n"
    "{format_instructions}\n\n"
    "Resume:\n{text}"
).partial(format_instructions=parser.get_format_instructions())

chain = prompt | llm | parser

# ------------------------------------------------------------------
# 4. Run and inspect results
# ------------------------------------------------------------------
profile = chain.invoke({"text": resume_text})

print("=== Parsed Resume Profile ===")
print(f"Name            : {profile.name}")
print(f"Email           : {profile.email}")
print(f"Skills          : {', '.join(profile.skills)}")
print(f"Experience      : {profile.experience_years} year(s)")
print(f"Education       : {profile.education}")
print(f"Current Role    : {profile.current_role}")