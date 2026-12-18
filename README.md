# Enterprise AI Customer Intelligence & Operations Platform

## 1. Project Overview

An Enterprise AI platform combining data engineering, machine learning, natural language processing, document analysis, Retrieval-Augmented Generation (RAG), and autonomous AI agents to support business intelligence and operations.

## 2. Key Features

### Data Engineering
- CSV, Excel, and JSON ingestion.
- Data cleaning and preprocessing.
- External API enrichment.
- Customer, sales, and ticket data processing.
- Exploratory data analysis and visualizations.

### Machine Learning
- Revenue prediction using Linear Regression, Ridge, and Lasso.
- Customer churn prediction.
- Ticket category and priority prediction.
- Customer segmentation using KMeans.
- Model evaluation and saved model artifacts.

### Natural Language Processing
- TF-IDF and Logistic Regression ticket classification.
- Sentiment analysis.
- Intent classification.
- Named entity recognition.
- Word embedding experiments.
- PyTorch text classification.
- DistilBERT ticket classification.

### Document Analysis
- PDF, DOCX, and TXT document processing.
- Structured resume information extraction.
- Candidate strengths and gaps analysis.
- Resume suitability evaluation.

### Retrieval-Augmented Generation
- Multi-format document ingestion.
- Document chunking and embeddings.
- Qdrant vector database.
- Hybrid vector and BM25 retrieval.
- Reciprocal Rank Fusion.
- Reranking and source citations.
- RAG evaluation.

### Autonomous AI Agent
- ReAct-style agent execution.
- Tool registry and JSON schemas.
- Customer and sales tools.
- Prediction and knowledge-base tools.
- Session and long-term memory.
- Prompt-injection and PII protection.
- Execution and cost limits.
- Human approval workflow.
- Audit logging.

### API and Frontend
- FastAPI backend.
- API-key authentication.
- Chat and agent endpoints.
- Streaming chat interface.
- Human approval interface.
- Conversation history and usage endpoints.

## 3. Technology Stack

- Python
- FastAPI
- PostgreSQL
- SQLAlchemy
- Qdrant
- Scikit-learn
- XGBoost
- PyTorch
- Hugging Face Transformers
- Sentence Transformers
- LangChain
- OpenRouter
- HTML, CSS, JavaScript

## 4. Project Structure

```text
enterprise-ai-platform/
│
├── data/
│   ├── raw/
│   ├── documents/
│   └── evaluation/
│
├── frontend/
├── reports/
├── src/
│   ├── agent/
│   ├── analytics/
│   ├── api/
│   ├── database/
│   ├── document_analyzer/
│   ├── ingestion/
│   ├── ml/
│   ├── nlp/
│   └── rag/
│
├── tests/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

Generated runtime files, local databases, virtual environments, and large model artifacts are excluded from the standard GitHub upload.

## 5. Installation
### Create a virtual environment

```powershell
py -3.14 -m venv .venv
```

### Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 6. Environment Configuration

Create a local `.env` file using `.env.example` as a template.

Configure the required variables:

```env
DATABASE_URL=postgresql+psycopg://postgres:password@localhost:5432/enterprise_ai
OPENROUTER_API_KEY=apikey 
API_KEY=mykey
AGENT_MODEL=openrouter/free
```

Use your own credentials and local database settings.



## 7. Database Setup

Ensure PostgreSQL is installed and running.

Create the project database and initialize its tables:

```powershell
python -m src.database.init_db
```

## 8. Run the Backend

Start the FastAPI application:

```powershell
python -m uvicorn src.api.main:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

Health endpoint:

http://127.0.0.1:8000/health

## 9. Run the Frontend

Open a separate terminal from the project root:

```powershell
python -m http.server 5500 --directory frontend
```

Open:

- Main interface: http://127.0.0.1:5500/index.html
- AI Agent interface: http://127.0.0.1:5500/agent.html

The frontend API URL is configured in `frontend/config.js`.

## 10. Run Tests

Execute the automated test suite:

```powershell
python -m pytest -v
```

## 11. Evaluation Results

### Machine Learning and NLP

The project includes TF-IDF baseline and DistilBERT ticket classification experiments.

Latest recorded test results:

| Model | Category Macro F1 | Priority Macro F1 |
|---|---:|---:|
| TF-IDF baseline | 0.7580 | 0.7368 |
| DistilBERT | 0.9578 | 0.7971 |

These are preliminary results from a small dataset containing template-generated synthetic examples. They should not be interpreted as proof of real-world generalization.

### Automated Tests

Latest recorded test run:

- 63 tests passed.
- 0 tests failed.
- 3 deprecation warnings.

### RAG Evaluation

The functional RAG evaluation completed 8 out of 8 resume questions, including appropriate responses when requested information was absent.

The RAGAS evaluation was partially completed. OpenRouter rate limits prevented completion of the full evaluation dataset. A complete 20-question RAGAS evaluation remains outstanding.

## 12. Model Artifacts

Trained model files are generated locally and are not included in the standard GitHub upload because some exceed GitHub's ordinary file-size limits.

Important artifact categories include:

- Churn prediction models.
- Revenue prediction models.
- Ticket classification models.
- DistilBERT models and checkpoints.
- Customer segmentation models.
- RAG embeddings and vector-store data.

Refer to the evaluation reports and source code for model details.

## 13. Security

- Store credentials in environment variables.
- Never commit `.env` files.
- Validate incoming API requests.
- Sanitize retrieved content and tool outputs.
- Apply API-key authentication.
- Require human approval for sensitive actions.
- Enforce execution limits and cost controls.

## 14. Future Improvements

- Complete RAGAS evaluation on the full golden-question dataset.
- Improve RAG evaluation reliability and citation consistency.
- Expand the ticket dataset with independently collected examples.
- Improve model deployment and artifact management.
- Extend integration testing and production monitoring.

## 15. Project Status

This project implements an integrated enterprise AI platform covering data engineering, predictive analytics, NLP, document intelligence, hybrid RAG, and autonomous agents.

Some external LLM-dependent operations require an available API quota, and the full RAGAS evaluation remains incomplete.
