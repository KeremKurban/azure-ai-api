# Azure AI API

This repository contains the FastAPI backend and Streamlit frontend for the Azure AI demo application.

## Components

- **FastAPI Backend**: REST API for LLM and ML model inference
- **Streamlit Frontend**: Web interface for testing models
- **API Documentation**: Interactive API docs

## Quick Start

1. Install dependencies:
```bash
# Using uv (recommended)
uv sync

# Or using pip
pip install -r requirements.txt
```

2. Configure environment variables:
```bash
cp .env.example .env
# Edit .env with your Azure configuration
```

3. Run the services:
```bash
# Backend API
python src/api/app.py

# Frontend (in another terminal)
streamlit run src/frontend/main.py
```

## API Endpoints

- `GET /health` - Health check
- `POST /api/v1/llm/chat` - LLM chat endpoint
- `POST /api/v1/ml/classify` - ML classification endpoint
- `GET /api/v1/models/status` - Model status
- `GET /api/v1/datasets/info` - Dataset information

## Environment Variables

```bash
AZURE_OPENAI_ENDPOINT=your-openai-endpoint
AZURE_OPENAI_API_KEY=your-api-key
AZURE_ML_ENDPOINT=your-ml-endpoint
AZURE_ML_API_KEY=your-ml-api-key
```
