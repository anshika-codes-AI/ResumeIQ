import streamlit as st
import os
from dotenv import load_dotenv
from typing import List, Optional
import json
from datetime import datetime

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_community.document_loaders import PyPDFLoader
from pydantic import BaseModel, Field

load_dotenv()

# ==========================================
# PAGE CONFIGURATION & STYLING
# ==========================================

st.set_page_config(
    page_title="ResumeIQ AI Recruiter",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for enhanced aesthetics
st.markdown("""
    <style>
    :root {
        --primary: #2563eb;
        --primary-dark: #1e40af;
        --accent: #7c3aed;
        --success: #10b981;
        --warning: #f59e0b;
        --danger: #ef4444;
        --bg-light: #f9fafb;
        --border: #e5e7eb;
    }
    
    .main {
        background: linear-gradient(135deg, #f9fafb 0%, #f3f4f6 100%);
    }
    
    .header-section {
        background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%);
        color: white;
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(37, 99, 235, 0.2);
    }
    
    .header-section h1 {
        margin: 0;
        font-size: 2.5rem;
        font-weight: 700;
    }
    
    .header-section p {
        margin: 0.5rem 0 0 0;
        font-size: 1.1rem;
        opacity: 0.9;
    }
    
    .stat-card {
        background: white;
        border: 2px solid var(--border);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        transition: all 0.3s ease;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }
    
    .stat-card:hover {
        border-color: var(--primary);
        box-shadow: 0 8px 24px rgba(37, 99, 235, 0.12);
        transform: translateY(-2px);
    }
    
    .stat-label {
        font-size: 0.875rem;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-weight: 600;
    }
    
    .stat-value {
        font-size: 1.875rem;
        font-weight: 700;
        color: var(--primary);
        margin: 0.5rem 0 0 0;
    }
    
    .match-score {
        font-size: 3rem;
        font-weight: 700;
        color: white;
    }
    
    .match-score-high {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
    }
    
    .match-score-medium {
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
    }
    
    .match-score-low {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
    }
    
    .skills-container {
        display: flex;
        flex-wrap: wrap;
        gap: 0.75rem;
        margin: 1rem 0;
    }
    
    .skill-badge {
        background: linear-gradient(135deg, #dbeafe 0%, #e0e7ff 100%);
        color: #1e40af;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-size: 0.875rem;
        font-weight: 600;
        border: 1px solid #93c5fd;
        display: inline-block;
    }
    
    .missing-skill-badge {
        background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%);
        color: #991b1b;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-size: 0.875rem;
        font-weight: 600;
        border: 1px solid #fca5a5;
        display: inline-block;
    }
    
    .analysis-section {
        background: white;
        border-left: 4px solid var(--primary);
        border-radius: 8px;
        padding: 1.5rem;
        margin: 1.5rem 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }
    
    .analysis-section h3 {
        margin-top: 0;
        color: var(--primary);
    }
    
    .chat-message {
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 8px;
        animation: slideIn 0.3s ease;
    }
    
    .chat-message.user {
        background: linear-gradient(135deg, #dbeafe 0%, #bfdbfe 100%);
        border-left: 4px solid var(--primary);
        margin-left: 2rem;
    }
    
    .chat-message.ai {
        background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
        border-left: 4px solid var(--success);
        margin-right: 2rem;
    }
    
    @keyframes slideIn {
        from {
            opacity: 0;
            transform: translateY(10px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .input-group {
        background: white;
        border: 2px solid var(--border);
        border-radius: 12px;
        padding: 1rem;
        margin: 1rem 0;
        transition: all 0.3s ease;
    }
    
    .input-group:focus-within {
        border-color: var(--primary);
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.1);
    }
    
    .button-primary {
        background: linear-gradient(135deg, #2563eb 0%, #1e40af 100%);
        color: white;
        border: none;
        padding: 0.75rem 1.5rem;
        border-radius: 8px;
        font-weight: 600;
        cursor: pointer;
        transition: all 0.3s ease;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3);
    }
    
    .button-primary:hover {
        box-shadow: 0 6px 20px rgba(37, 99, 235, 0.4);
        transform: translateY(-2px);
    }
    
    .empty-state {
        text-align: center;
        padding: 3rem 1rem;
        color: #6b7280;
    }
    
    .empty-state-icon {
        font-size: 3rem;
        margin-bottom: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# INITIALIZATION
# ==========================================

@st.cache_resource
def init_llm():
    """Initialize LLM with caching"""
    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0,
        timeout=30
    )

llm = init_llm()

# ==========================================
# PYDANTIC MODELS
# ==========================================

class ResumeProfile(BaseModel):
    name: str = Field(description="Candidate full name")
    skills: List[str] = Field(description="List of technical and professional skills")
    experience_years: int = Field(description="Years of professional experience")
    education: str = Field(description="Highest level of education")

parser = PydanticOutputParser(pydantic_object=ResumeProfile)

# ==========================================
# HEADER
# ==========================================

st.markdown("""
    <div class="header-section">
        <h1>🤖 ResumeIQ</h1>
        <p>AI-Powered Resume & Job Matching Analysis</p>
    </div>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    st.header("📁 Upload & Configure")
    
    uploaded_file = st.file_uploader(
        "📄 Upload Resume (PDF)",
        type=["pdf"],
        help="Upload a PDF resume to analyze"
    )
    
    st.divider()
    
    job_description = st.text_area(
        "💼 Paste Job Description",
        height=250,
        placeholder="Paste the job description here...",
        help="Include job title, requirements, and qualifications"
    )
    
    st.divider()
    
    st.subheader("⚙️ Settings")
    show_detailed = st.checkbox("Show detailed analysis", value=True)
    auto_suggest = st.checkbox("AI improvement suggestions", value=True)

# ==========================================
# MAIN CONTENT
# ==========================================

if uploaded_file and job_description:
    
    # Save and process resume
    with st.spinner("📖 Processing resume..."):
        try:
            with open("temp_resume.pdf", "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            loader = PyPDFLoader("temp_resume.pdf")
            docs = loader.load()
            resume_text = "\n".join(d.page_content for d in docs)
            
            if not resume_text.strip():
                st.error("❌ Could not extract text from PDF. Please ensure it's a valid PDF.")
                st.stop()
        
        except Exception as e:
            st.error(f"❌ Error processing PDF: {str(e)}")
            st.stop()
    
    # Parse resume
    with st.spinner("🔍 Analyzing resume..."):
        try:
            resume_prompt = ChatPromptTemplate.from_template("""
            Extract structured resume information from the following resume text.

            {format_instructions}

            Resume:
            {text}
            """).partial(format_instructions=parser.get_format_instructions())
            
            resume_chain = resume_prompt | llm | parser
            profile = resume_chain.invoke({"text": resume_text})
        
        except Exception as e:
            st.error(f"❌ Error parsing resume: {str(e)}")
            st.stop()
    
    # ==========================================
    # CANDIDATE PROFILE SECTION
    # ==========================================
    
    st.markdown("## 👤 Candidate Profile")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
            <div class="stat-card">
                <div class="stat-label">Name</div>
                <div class="stat-value" style="font-size: 1.5rem;">{}</div>
            </div>
        """.format(profile.name), unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
            <div class="stat-card">
                <div class="stat-label">Experience</div>
                <div class="stat-value">{profile.experience_years} yrs</div>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
            <div class="stat-card">
                <div class="stat-label">Education</div>
                <div class="stat-value" style="font-size: 1.2rem;">{profile.education[:20]}</div>
            </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
            <div class="stat-card">
                <div class="stat-label">Skills</div>
                <div class="stat-value">{len(profile.skills)}</div>
            </div>
        """, unsafe_allow_html=True)
    
    # Skills display
    st.markdown("### 🛠️ Skills")
    st.markdown("""
        <div class="skills-container">
    """ + "".join([f'<span class="skill-badge">{skill}</span>' for skill in profile.skills]) + """
        </div>
    """, unsafe_allow_html=True)
    
    # ==========================================
    # JD MATCHING ANALYSIS
    # ==========================================
    
    with st.spinner("📊 Analyzing job match..."):
        try:
            jd_prompt = ChatPromptTemplate.from_template("""
            You are an expert recruiter. Analyze the match between the candidate and job.

            Job Description:
            {jd}

            Candidate Profile:
            Name: {name}
            Years of Experience: {exp_years}
            Education: {education}
            Skills: {skills}

            Provide a detailed analysis in the following JSON format:
            {{
                "match_score": <0-100>,
                "matching_skills": [<list of matching skills>],
                "missing_skills": [<list of missing skills>],
                "strengths": [<top 3 candidate strengths relative to job>],
                "weaknesses": [<top 3 areas for improvement>],
                "recommendation": "<hiring recommendation: STRONG FIT|GOOD FIT|POTENTIAL|NOT A FIT>"
            }}
            """)
            
            jd_chain = jd_prompt | llm | StrOutputParser()
            
            analysis_raw = jd_chain.invoke({
                "jd": job_description,
                "name": profile.name,
                "exp_years": profile.experience_years,
                "education": profile.education,
                "skills": ", ".join(profile.skills)
            })
            
            # Parse JSON from response
            try:
                import json
                json_start = analysis_raw.find('{')
                json_end = analysis_raw.rfind('}') + 1
                analysis = json.loads(analysis_raw[json_start:json_end])
            except:
                st.warning("Could not parse detailed analysis. Showing raw response.")
                analysis = {"raw": analysis_raw}
        
        except Exception as e:
            st.error(f"❌ Error in JD analysis: {str(e)}")
            analysis = {}
    
    st.markdown("## 📊 Job Match Analysis")
    
    if "match_score" in analysis:
        score = analysis["match_score"]
        
        # Match score card
        score_class = "match-score-high" if score >= 75 else "match-score-medium" if score >= 50 else "match-score-low"
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown(f"""
                <div class="stat-card {score_class}" style="text-align: center; color: white; background: linear-gradient(135deg, {'#10b981' if score >= 75 else '#f59e0b' if score >= 50 else '#ef4444'} 0%, {'#059669' if score >= 75 else '#d97706' if score >= 50 else '#dc2626'} 100%);">
                    <div class="match-score">{score}</div>
                    <div style="font-size: 1rem; font-weight: 600;">Match Score</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            rec_color = {"STRONG FIT": "#10b981", "GOOD FIT": "#3b82f6", "POTENTIAL": "#f59e0b", "NOT A FIT": "#ef4444"}
            rec = analysis.get("recommendation", "UNKNOWN")
            color = rec_color.get(rec, "#6b7280")
            
            st.markdown(f"""
                <div class="stat-card" style="border-left: 4px solid {color};">
                    <div class="stat-label">Recommendation</div>
                    <div class="stat-value" style="color: {color}; font-size: 1.5rem;">{rec}</div>
                </div>
            """, unsafe_allow_html=True)
        
        st.divider()
        
        # Matching skills
        if analysis.get("matching_skills"):
            st.markdown("### ✅ Matching Skills")
            st.markdown("""
                <div class="skills-container">
            """ + "".join([f'<span class="skill-badge">{skill}</span>' for skill in analysis["matching_skills"]]) + """
                </div>
            """, unsafe_allow_html=True)
        
        # Missing skills
        if analysis.get("missing_skills"):
            st.markdown("### ⚠️ Missing Skills")
            st.markdown("""
                <div class="skills-container">
            """ + "".join([f'<span class="missing-skill-badge">{skill}</span>' for skill in analysis["missing_skills"]]) + """
                </div>
            """, unsafe_allow_html=True)
        
        st.divider()
        
        if show_detailed:
            col1, col2 = st.columns(2)
            
            with col1:
                if analysis.get("strengths"):
                    st.markdown("### 💪 Strengths")
                    for i, strength in enumerate(analysis["strengths"], 1):
                        st.write(f"**{i}.** {strength}")
            
            with col2:
                if analysis.get("weaknesses"):
                    st.markdown("### 🎯 Areas for Improvement")
                    for i, weakness in enumerate(analysis["weaknesses"], 1):
                        st.write(f"**{i}.** {weakness}")
    
    # ==========================================
    # AI RECRUITER CHAT
    # ==========================================
    
    st.markdown("## 💬 Ask the AI Recruiter")
    
    # Initialize chat history
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    
    # Display chat history
    chat_container = st.container()
    
    with chat_container:
        for message in st.session_state.chat_messages:
            if message["role"] == "user":
                st.markdown(f"""
                    <div class="chat-message user">
                        <strong>You:</strong> {message["content"]}
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                    <div class="chat-message ai">
                        <strong>🤖 AI Recruiter:</strong> {message["content"]}
                    </div>
                """, unsafe_allow_html=True)
    
    # Chat input
    col1, col2 = st.columns([5, 1])
    
    with col1:
        question = st.text_input(
            "Ask a question about the candidate",
            placeholder="e.g., What's the candidate's strongest qualification?",
            key="question_input"
        )
    
    with col2:
        ask_button = st.button("📤 Send", use_container_width=True)
    
    if ask_button and question:
        with st.spinner("🤔 Thinking..."):
            try:
                qa_prompt = ChatPromptTemplate.from_template("""
                You are an expert AI recruiter assistant. Answer questions about the candidate and their fit for the role.

                Candidate Profile:
                - Name: {name}
                - Experience: {exp_years} years
                - Education: {education}
                - Skills: {skills}

                Job Description:
                {jd}

                Previous Analysis:
                {analysis}

                Question: {question}

                Provide a helpful, professional response based on the candidate profile and job requirements.
                """)
                
                qa_chain = qa_prompt | llm | StrOutputParser()
                
                response = qa_chain.invoke({
                    "question": question,
                    "name": profile.name,
                    "exp_years": profile.experience_years,
                    "education": profile.education,
                    "skills": ", ".join(profile.skills),
                    "jd": job_description,
                    "analysis": json.dumps(analysis, indent=2) if isinstance(analysis, dict) else analysis
                })
                
                # Add to chat history
                st.session_state.chat_messages.append({"role": "user", "content": question})
                st.session_state.chat_messages.append({"role": "assistant", "content": response})
                
                # Rerun to display new message
                st.rerun()
            
            except Exception as e:
                st.error(f"❌ Error processing question: {str(e)}")
    
    # Clear chat button
    if st.session_state.chat_messages:
        if st.button("🗑️ Clear Chat History", use_container_width=False):
            st.session_state.chat_messages = []
            st.rerun()

else:
    # Empty state
    st.markdown("""
        <div class="empty-state">
            <div class="empty-state-icon">📋</div>
            <h2>Get Started with ResumeIQ</h2>
            <p>Upload a resume and paste a job description to begin AI-powered analysis</p>
            <p style="font-size: 0.9rem; color: #9ca3af;">
                👈 Use the sidebar to upload your files
            </p>
        </div>
    """, unsafe_allow_html=True)

# Cleanup
if os.path.exists("temp_resume.pdf"):
    try:
        os.remove("temp_resume.pdf")
    except:
        pass