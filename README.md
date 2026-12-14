# Multimodal Agentic AI Assistant

### Design and Development of a Multimodal Tool-Augmented Multi-Agent AI Assistant

## About the Project

The Multimodal Agentic AI Assistant is a project focused on building an intelligent assistant that can understand and respond to different types of user requests.

The idea behind this project is to bring several AI capabilities together in one system rather than relying on a single model to handle every task. It uses an orchestrator to understand what the user needs and forwards the request to the most suitable specialised agent.

The system brings together large language models, document processing, Retrieval-Augmented Generation (RAG), image understanding, web research and coding assistance through a single interactive interface.

## Project Overview

The application follows a multi-agent architecture in which each agent is responsible for a particular task.

When a user submits a request, the Orchestrator Agent analyses it and selects the appropriate specialist. The selected agent processes the request and returns its response through the application.

The main aim is to make the system modular and easier to extend, while allowing different AI capabilities to work together within one application.

## Key Features

- **Intelligent Request Classification:** The Orchestrator Agent identifies the type of request and directs it to the relevant specialist agent.
- **Document Processing and RAG:** Supports PDF and DOCX documents, allowing users to upload files and ask questions about their contents using a retrieval-based approach.
- **Image and Screenshot Understanding:** Uses a vision-language model to analyse uploaded images and screenshots.
- **Web Research:** Retrieves information from online sources and extracts relevant webpage content.
- **Coding Assistance:** Helps users generate, understand, debug and review programming code.
- **General Conversation:** Handles everyday questions and requests that do not require a specialised agent.
- **Workflow Coordination:** Uses LangGraph to manage the communication and execution flow between agents.
- **Interactive Chat Interface:** Provides a user-friendly interface developed with Streamlit.
- **Basic Response Checks:** Includes a verification stage that checks whether a response has been generated and records relevant workflow information.

## System Architecture

The system is organised around an Orchestrator Agent and five specialist agents. Each specialist focuses on a particular category of task.

```text
                  User Request
                       |
                       v
               Streamlit Interface
                       |
                       v
               Orchestrator Agent
                       |
                Request Classification
                       |
       +---------------+---------------+
       |       |       |       |       |
       v       v       v       v       v
   Document  Vision   Web   Coding  General
    Agent    Agent   Agent   Agent   Agent
       |       |       |       |       |
       +-------+-------+-------+-------+
                       |
                       v
                Verification Node
                       |
                       v
                 Final Response
                       |
                       v
                Streamlit Interface
```

## Specialist Agents

| Agent | Main Responsibility |
|---|---|
| Orchestrator Agent | Understands the user's request and selects the appropriate specialist. |
| Document Agent | Processes documents and retrieves relevant information using RAG. |
| Vision Agent | Analyses uploaded images and screenshots. |
| Web Research Agent | Searches online sources and extracts relevant information. |
| Coding Agent | Supports code generation, explanation, debugging and review. |
| General Agent | Handles general questions and conversational requests. |

## Technologies and Tools

The project uses a combination of Python libraries, AI models and development frameworks.

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Main Language Model | Qwen3 14B |
| Vision-Language Model | Qwen2.5-VL 3B |
| Agent Orchestration | LangGraph |
| LLM Integration | LangChain Ollama |
| Vector Database | ChromaDB |
| Embedding Models | Sentence Transformers |
| Document Processing | PyMuPDF, python-docx |
| Image Processing | Pillow, Pytesseract |
| Web Research | DuckDuckGo Search, BeautifulSoup, Trafilatura, Requests |
| User Interface | Streamlit |
| Data Handling | Pandas, NumPy |

## Project Structure

```text
Multimodal_Agentic_AI/
│
├── agents/
│   ├── coding_agent.py
│   ├── document_agent.py
│   ├── general_agent.py
│   ├── llm_client.py
│   ├── orchestrator.py
│   ├── vision_agent.py
│   ├── web_agent.py
│   └── workflow.py
│
├── data/
│   ├── uploads/
│   └── vector_db/
│
└── app.py
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Aftaab2602/Multimodal-Agentic-AI.git
cd Multimodal-Agentic-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**
```bash
venv\Scripts\activate
```

**Linux/macOS**
```bash
source venv/bin/activate
```

### 3. Install the Required Libraries

```bash
pip install langgraph langchain-ollama streamlit chromadb sentence-transformers pymupdf python-docx pillow pytesseract beautifulsoup4 trafilatura ddgs requests pandas matplotlib
```

### 4. Install Ollama and Download the Models

Install Ollama from:

https://ollama.com/

Download the models required by the application:

```bash
ollama pull qwen3:14b
ollama pull qwen2.5vl:3b
```

Make sure the Ollama service is running before starting the application.

### 5. Run the Application

From the project directory, execute:

```bash
streamlit run app.py
```

Streamlit will provide a local URL through which the application can be accessed.

## Current Limitations

- The quality of responses depends on the selected AI models and the information provided by users.
- Extracting information from scanned or image-based research papers may require additional OCR processing.
- Web research depends on website accessibility and the availability of online information.
- The verification stage performs basic workflow and response checks. It does not independently confirm the factual accuracy of generated answers.
- Running the models locally requires suitable hardware resources, particularly for larger language models.

## Project Aim

The aim of this project is to explore how multiple specialised AI agents can work together to create a single assistant capable of handling different types of tasks.

By combining language models, document retrieval, image understanding, web research and coding assistance, the project demonstrates a practical approach to developing a modular multimodal AI system.

---

**Academic Project:** Intelligent Systems Coursework  
**Project Category:** Artificial Intelligence / Multi-Agent Systems  
**Primary Framework:** LangGraph  
**Application Interface:** Streamlit
