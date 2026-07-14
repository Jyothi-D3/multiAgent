"""
TechVest Junior AI Engineer – Job Description and Scoring Rubric
"""

JOB_DESCRIPTION = """
POSITION: Junior AI Engineer
COMPANY: TechVest
LOCATION: Bangalore, India (Hybrid)
TYPE: Full-time

ABOUT THE ROLE
TechVest is building the next generation of AI-powered financial intelligence tools.
We are looking for a Junior AI Engineer who can write clean Python, implement
ML pipelines, and integrate LLM-based features into production services.

RESPONSIBILITIES
- Build and maintain ML/AI pipelines in Python
- Integrate LLM APIs (OpenAI, Anthropic, etc.) into backend services
- Collaborate in a small team (2-4 engineers) on AI feature development
- Write unit and integration tests for AI components
- Participate in code reviews and technical discussions
- Document models, experiments, and architecture decisions

REQUIRED SKILLS
- Python (proficient): data structures, OOP, async programming
- Machine Learning fundamentals: supervised/unsupervised learning, model evaluation
- LLM tooling: prompt engineering, API integration, RAG basics
- Version control: Git, GitHub workflows
- Communication: ability to explain technical decisions to non-technical stakeholders

NICE TO HAVE
- Experience with LangChain, LangGraph, or similar agent frameworks
- FastAPI or Flask for serving ML models
- Cloud platforms (AWS, GCP, or Azure)
- Familiarity with vector databases (Pinecone, Weaviate, ChromaDB)

EXPERIENCE
0-2 years of professional experience, or strong project portfolio demonstrating the above skills.
"""

SCORING_RUBRIC = {
    "criteria": [
        {
            "name": "Python & Software Engineering",
            "weight": 0.30,
            "description": "Proficiency in Python, OOP, clean code, testing practices",
            "levels": {
                0: "No evidence of Python skills",
                1: "Basic scripts only, no structure or OOP",
                2: "Functional Python with some structure; minor gaps",
                3: "Solid OOP, modular code, tests mentioned",
                4: "Strong Python across multiple real projects with testing",
                5: "Exceptional Python – open source, advanced patterns, CI/CD"
            }
        },
        {
            "name": "ML / AI Fundamentals",
            "weight": 0.25,
            "description": "Understanding of ML concepts, model training, evaluation, deployment",
            "levels": {
                0: "No evidence of ML knowledge",
                1: "Awareness only – listed ML as interest with no project",
                2: "One basic ML project (e.g. Kaggle notebook, linear regression)",
                3: "Multiple ML projects with evaluation metrics and interpretation",
                4: "End-to-end ML pipeline including deployment or serving",
                5: "Research-level ML work, published results or production model"
            }
        },
        {
            "name": "LLM Tooling & Prompt Engineering",
            "weight": 0.25,
            "description": "Hands-on experience with LLMs, APIs, RAG, agent frameworks",
            "levels": {
                0: "No evidence of LLM work",
                1: "Only used ChatGPT as end user, no API integration",
                2: "Called OpenAI/Anthropic API in a simple script",
                3: "Built a RAG system or chatbot with LangChain/LlamaIndex",
                4: "Built agents, tool-calling pipelines, or fine-tuned a model",
                5: "Production LLM systems, contributions to LLM tooling ecosystem"
            }
        },
        {
            "name": "Collaboration & Team Projects",
            "weight": 0.10,
            "description": "Worked in a team, used Git, contributed to shared codebase",
            "levels": {
                0: "No evidence of team work",
                1: "Solo projects only",
                2: "Pair or small group academic projects",
                3: "Led or contributed to a team project with Git workflow",
                4: "Multiple collaborative projects with clear individual contribution",
                5: "Open source contributor or team tech lead"
            }
        },
        {
            "name": "Communication & Documentation",
            "weight": 0.10,
            "description": "Clarity of resume, project descriptions, technical writing",
            "levels": {
                0: "Incomprehensible or missing descriptions",
                1: "Very sparse – only job titles, no descriptions",
                2: "Basic descriptions with some technical detail",
                3: "Clear, structured descriptions with quantified outcomes",
                4: "Strong technical writing, linked portfolio or publications",
                5: "Exceptional communicator – blog, talks, or published work"
            }
        }
    ],
    "threshold_score": 3.0,
    "max_score": 5.0,
    "evidence_rule": "Every score must cite a specific line or item from the resume. No evidence = 0 points for that criterion."
}
