# 🤖 ResumeIQ Agent – AI Resume Analyzer & Recruiter Assistant

ResumeIQ Agent is an **AI-powered resume analysis system** that evaluates a candidate's resume against a job description and provides intelligent insights such as **ATS match score, skill gap analysis, and recruiter-style feedback**.

Built using **LangChain, Groq LLMs, and Streamlit**, the system also allows users to **interactively ask questions about a candidate's resume** like an AI recruiter.

---

## 🚀 Features

### 📄 Resume Parsing

* Extracts structured information from PDF resumes
* Identifies:

  * Candidate name
  * Technical skills
  * Years of experience
  * Education

### 📊 Job Description Matching

* Compares candidate profile with a job description
* Generates:

  * Match score (0–100)
  * Matching skills
  * Missing skills
  * Top improvement suggestions

### 💬 AI Recruiter Chat

* Interactive Q&A about the candidate
* Ask questions like:

  * *"Is this candidate ready for a senior role?"*
  * *"What skills should they improve?"*
  * *"Are they a good match for this job?"*

### 🎨 Streamlit Dashboard

* Upload resume
* Paste job description
* View match analysis
* Chat with AI recruiter

---

## 🧠 Tech Stack

* **Python**
* **LangChain**
* **Groq LLM (Llama 3.1)**
* **Pydantic**
* **Streamlit**
* **PDF Loader (LangChain Community)**

---

## 📂 Project Structure

```
ResumeIQ Agent
│
├── .env
├── .env.example
├── 01_first_chain.py
├── 02_pdf_loader_structured_output.py
├── 03_full_resumeiq_pipeline.py
├── streamlit_app.py
├── resume.pdf
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

### 1️⃣ Clone the repository

```
git clone https://github.com/yourusername/resumeiq-agent.git
cd resumeiq-agent
```

### 2️⃣ Install dependencies

```
pip install -r requirements.txt
```

### 3️⃣ Add your Groq API key

Create a `.env` file:

```
GROQ_API_KEY=your_api_key_here
```

You can get an API key from:

👉 https://console.groq.com

---

## ▶️ Running the Project

### Run the Streamlit Dashboard

```
python -m streamlit run streamlit_app.py
```

Then open:

```
http://localhost:8501
```

---

## 🖥️ How It Works

### Step 1 – Resume Parsing

The system loads a resume PDF and extracts structured information using an LLM.

### Step 2 – Job Description Scoring

The candidate profile is compared with the job description to compute:

* Match score
* Skill alignment
* Missing skills
* Improvement suggestions

### Step 3 – AI Recruiter Chat

Users can ask questions about the candidate and receive intelligent answers based on the resume and job description.

---

## 💡 Example Questions to Ask the AI

* "Is this candidate suitable for a senior role?"
* "What skills are missing?"
* "How can the candidate improve their resume?"
* "Would you shortlist this candidate?"

---

## 🧪 Example Output

```
Match Score: 82%

Matching Skills:
Python, FastAPI, Docker, PostgreSQL

Missing Skills:
CI/CD pipelines

Suggestions:
1. Gain experience with CI/CD tools like Jenkins or GitHub Actions
2. Highlight leadership experience
3. Add measurable achievements in previous roles
```

---

## 🔮 Future Improvements

* Resume **ATS scoring engine**
* **Vector database (RAG)** for resume search
* Support for **multiple resumes**
* **Skill match visualizations**
* Recruiter **analytics dashboard**
* Export **candidate evaluation reports**

---

## 📸 Demo (Optional)

You can add screenshots of the Streamlit UI here.

Example:

```
screenshots/dashboard.png
```

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.

---

## 📜 License

This project is licensed under the MIT License.

---

## ⭐ If you like this project

Give it a ⭐ on GitHub and feel free to fork it!
