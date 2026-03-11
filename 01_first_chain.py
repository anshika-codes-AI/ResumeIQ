from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq  # <-- use Groq client
from dotenv import load_dotenv
import os

load_dotenv()
os.environ.get("GROQ_API_KEY")  # Should return your key
# Initialize LLM
llm = ChatGroq(
    model="llama-3.1-8b-instant",  # check available Groq models in your account
    temperature=0
)



# Create a prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system","You are an expert HR consultant and resume analyst"),
("human","Analyze this resume text and extract key information:\n{resume_text}")
    ]
)

chain = prompt | llm | StrOutputParser()

sample_resume = """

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

result = chain.invoke({"resume_text":sample_resume})
print(result)