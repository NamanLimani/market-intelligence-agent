
# Autonomous Market Intelligence Agent

A full-stack, multi-tenant AI SaaS platform that provides real-time, factual market insights. This system integrates a Retrieval-Augmented Generation (RAG) pipeline with a custom LoRA fine-tuned Large Language Model, orchestrated through a decoupled microservice architecture.

##  Project Overview

This project bridges the gap between raw financial data and actionable intelligence. Rather than relying on generic LLM knowledge, the agent fetches live market data, embeds it into a vector database, and restricts the AI's generation strictly to the retrieved context. 

### Core Features
* **Agentic RAG Pipeline:** Uses FAISS and sentence transformers for semantic search against live market news.
* **Custom Fine-Tuned LLM:** Utilizes Parameter-Efficient Fine-Tuning (PEFT/LoRA) on the TinyLlama 1.1B parameter model to optimize for financial context and conversational strictness.
* **Decoupled Microservices:** A stateless Streamlit frontend communicating securely with a robust FastAPI backend.
* **Multi-Tenant Isolation & Security:** Implements JWT-based OAuth2 authentication. MongoDB securely partitions chat histories (session state memory) by user, ensuring absolute data privacy.
* **Hybrid Containerization:** Uses Docker Compose to containerize the database and UI layers while maintaining bare-metal execution for heavy LLM inference, bypassing macOS hypervisor memory limits.

---

##  Repository Structure & File Operations

* `data_pipeline.py`: The ingestion engine. Uses Apache Spark (PySpark) to extract, transform, and load (ETL) live financial news and stock data from external APIs.
* `rag_builder.py`: The vectorization script. Converts the ingested text data into mathematical embeddings using `all-MiniLM-L6-v2` and builds the FAISS index for high-speed similarity search.
* `finetune.py`: The machine learning script. Configures the LoRA adapters and trains the base TinyLlama model on financial datasets to improve domain-specific reasoning.
* `api_server.py`: The core backend brain. A FastAPI server that handles JWT user authentication, manages conversational memory via MongoDB, executes the FAISS context retrieval, and generates the final LLM response.
* `app.py`: The client-facing UI. A stateless Streamlit dashboard featuring a ChatGPT-style interface, thread management, and real-time interaction with the FastAPI backend.
* `Dockerfile.frontend` & `Dockerfile.backend`: Build instructions for containerizing the Python environments, including critical build-time OS security patches.
* `docker-compose.yml`: The orchestration file that links the MongoDB container and Streamlit UI within an isolated virtual network.
* `.env`: (Ignored in Git) Stores critical secrets, cryptographic keys, and API tokens.

---

##  Prerequisites & API Keys

To run this data pipeline locally, you must generate your own free API keys for the data sources and LLM hub.

1.  **News API:** Used for scraping global market headlines. [Get a free key here](https://newsapi.org/).
2.  **Alpha Vantage:** Used for retrieving quantitative stock market data. [Get a free key here](https://www.alphavantage.co/support/#api-key).
3.  **Hugging Face:** Required to download the base TinyLlama model and embedding models. [Generate an access token here](https://huggingface.co/settings/tokens).

**Environment Setup:**
Create a `.env` file in the root directory and add your keys:
```env
NEWS_API_KEY=your_news_api_key
ALPHA_VANTAGE_KEY=your_alpha_vantage_key
HF_TOKEN=your_huggingface_token
JWT_SECRET_KEY=your_generated_secure_hex_key
```

---

##  How to Run the Architecture

Due to the heavy memory requirements of LLM inference (which can cause `mmap` allocation failures in local macOS Docker VMs like Colima/Docker Desktop), this project uses a **Hybrid Execution Model**.

### Step 1: Install Dependencies
Ensure you have Python 3.11+ installed. Create a virtual environment and install the required packages:
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Step 2: Start the Inference Backend (Native)
Run the heavy FastAPI server natively to leverage bare-metal RAM and Apple Silicon/local GPU compute.
```bash
python -m uvicorn api_server:app --reload
```
*Wait until the terminal reads: `Application startup complete.`*

### Step 3: Start the Database & UI (Dockerized)
Open a second terminal instance. Use Docker Compose to spin up the MongoDB instance and the Streamlit frontend. The UI is configured to communicate with the native backend via `host.docker.internal`.
```bash
docker compose up --build
```

### Step 4: Access the Agent
Once the containers are running, open your web browser and navigate to:
**http://localhost:8501**

From the sidebar, use the **Register** tab to create a secure user account, then log in to begin querying the market intelligence agent.