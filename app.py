# Updated FastAPI Backend with Environment Variables
# Now using .env file for all configuration

import os
import json
import requests
from typing import Dict, Any, Optional
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi.responses import Response

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="Azure AI Demo API",
    description="Backend API for Azure AI Studio LLM and ML Classification demos",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Update with your Streamlit URL in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load configuration from environment variables
class Config:
    # Azure OpenAI Configuration
    AZURE_OPENAI_ENDPOINT = os.getenv('AZURE_OPENAI_ENDPOINT')
    AZURE_OPENAI_API_KEY = os.getenv('AZURE_OPENAI_API_KEY')
    AZURE_OPENAI_API_VERSION = os.getenv('AZURE_OPENAI_API_VERSION', '2024-02-15-preview')
    
    # Model deployments
    BASE_MODEL = os.getenv('AZURE_OPENAI_BASE_MODEL', 'gpt-4o')
    SFT_MODEL = os.getenv('AZURE_OPENAI_SFT_MODEL', 'your-sft-model-deployment')
    DPO_MODEL = os.getenv('AZURE_OPENAI_DPO_MODEL', 'your-dpo-model-deployment')
    
    # Azure ML Configuration
    AZURE_ML_ENDPOINT = os.getenv('AZURE_ML_ENDPOINT')
    AZURE_ML_API_KEY = os.getenv('AZURE_ML_API_KEY')
    
    # Application settings
    FASTAPI_HOST = os.getenv('FASTAPI_HOST', '0.0.0.0')
    FASTAPI_PORT = int(os.getenv('FASTAPI_PORT', 8000))
    DEBUG = os.getenv('DEBUG', 'False').lower() == 'true'
    
    @classmethod
    def validate_config(cls):
        """Validate required configuration"""
        if cls.DEBUG:
            print("🐛 Debug mode enabled")
        
        missing_vars = []
        if not cls.AZURE_OPENAI_ENDPOINT:
            missing_vars.append('AZURE_OPENAI_ENDPOINT')
        if not cls.AZURE_OPENAI_API_KEY:
            missing_vars.append('AZURE_OPENAI_API_KEY')
            
        if missing_vars:
            print(f"⚠️  Missing environment variables: {missing_vars}")
            print("📝 LLM endpoints will use fallback responses")

# Validate configuration on startup
config = Config()
config.validate_config()

# Pydantic models
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    model_type: str = "base"

class ClassificationRequest(BaseModel):
    age: int
    income: float
    spending_score: int
    years_customer: int

class ClassificationResponse(BaseModel):
    prediction: int
    probability: Dict[str, float]
    endpoint_used: Optional[str] = None

@app.get("/")
async def root():
    """Root endpoint with configuration info"""
    return {
        "message": "Azure AI Demo API",
        "status": "active",
        "config": {
            "openai_endpoint_configured": bool(config.AZURE_OPENAI_ENDPOINT),
            "ml_endpoint_configured": bool(config.AZURE_ML_ENDPOINT),
            "debug_mode": config.DEBUG
        },
        "endpoints": {
            "llm_chat": "/api/v1/llm/chat",
            "classification": "/api/v1/ml/classify",
            "health": "/health",
            "models_status": "/api/v1/models/status",
            "datasets_info": "/api/v1/datasets/info"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy", 
        "message": "API is running",
        "environment": "development" if config.DEBUG else "production"
    }

@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)
    
@app.post("/api/v1/llm/chat")
async def chat_with_llm(request: ChatRequest):
    """
    Chat with fine-tuned LLM models
    Supports base, SFT, and DPO models
    """
    try:
        # Format messages for Azure OpenAI
        formatted_messages = [
            {"role": msg.role, "content": msg.content} 
            for msg in request.messages
        ]
        
        # Select deployment based on model type
        deployment_map = {
            "base": config.BASE_MODEL,
            "sft": config.SFT_MODEL,
            "dpo": config.DPO_MODEL
        }
        
        deployment_name = deployment_map.get(request.model_type, config.BASE_MODEL)
        
        # Try Azure OpenAI API call if configured
        if config.AZURE_OPENAI_ENDPOINT and config.AZURE_OPENAI_API_KEY:
            headers = {
                "Content-Type": "application/json",
                "api-key": config.AZURE_OPENAI_API_KEY
            }
            
            payload = {
                "messages": formatted_messages,
                "max_tokens": 500,
                "temperature": 0.7
            }
            
            url = f"{config.AZURE_OPENAI_ENDPOINT}/openai/deployments/{deployment_name}/chat/completions?api-version={config.AZURE_OPENAI_API_VERSION}"
            
            try:
                response = requests.post(url, headers=headers, json=payload, timeout=30)
                
                if response.status_code == 200:
                    result = response.json()
                    return {
                        "response": result["choices"][0]["message"]["content"],
                        "model_type": request.model_type,
                        "deployment": deployment_name,
                        "tokens_used": result["usage"]["total_tokens"],
                        "endpoint_used": "azure_openai"
                    }
                else:
                    if config.DEBUG:
                        print(f"Azure OpenAI API error: {response.status_code} - {response.text}")
            
            except requests.exceptions.RequestException as e:
                if config.DEBUG:
                    print(f"Request exception: {e}")
        
        # Fallback responses for demo/development
        fallback_responses = {
            "base": f"This is a basic response from the base model addressing: {formatted_messages[-1]['content'][:100]}...",
            "sft": f"As a technical AI assistant trained with supervised fine-tuning, I can provide detailed explanations about {formatted_messages[-1]['content'][:50]}. This response demonstrates enhanced technical communication capabilities developed through specialized training data.",
            "dpo": f"Based on human preference optimization, I aim to provide the most helpful and accurate response about {formatted_messages[-1]['content'][:50]}. This model has been fine-tuned using direct preference optimization to align with human values and provide superior response quality."
        }
        
        return {
            "response": fallback_responses.get(request.model_type, fallback_responses["base"]),
            "model_type": request.model_type,
            "deployment": deployment_name,
            "tokens_used": 0,
            "endpoint_used": "fallback",
            "note": "Using fallback response - configure AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY for live model access"
        }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM chat error: {str(e)}")

@app.post("/api/v1/ml/classify", response_model=ClassificationResponse)
async def classify_customer(request: ClassificationRequest):
    """
    Classify customer purchase probability using Azure ML endpoint
    """
    try:
        # Prepare data for Azure ML endpoint
        input_data = {
            "age": request.age,
            "income": request.income,
            "spending_score": request.spending_score,
            "years_customer": request.years_customer
        }
        
        # Try Azure ML API call if configured
        if config.AZURE_ML_ENDPOINT and config.AZURE_ML_API_KEY:
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {config.AZURE_ML_API_KEY}"
            }
            
            try:
                response = requests.post(
                    config.AZURE_ML_ENDPOINT, 
                    headers=headers, 
                    json=input_data,
                    timeout=30
                )
                
                if response.status_code == 200:
                    result = response.json()
                    return ClassificationResponse(
                        **result,
                        endpoint_used="azure_ml"
                    )
                else:
                    if config.DEBUG:
                        print(f"Azure ML API error: {response.status_code} - {response.text}")
                        
            except requests.exceptions.RequestException as e:
                if config.DEBUG:
                    print(f"Request exception: {e}")
        
        # Fallback prediction logic for demo/development
        # Simple scoring logic based on features
        score = (
            (request.income / 100000) * 0.3 + 
            (request.spending_score / 100) * 0.4 + 
            (request.years_customer / 20) * 0.2 +
            (request.age / 80) * 0.1
        )
        
        will_purchase_prob = min(max(score, 0.1), 0.9)
        will_not_purchase_prob = 1 - will_purchase_prob
        
        return ClassificationResponse(
            prediction=1 if will_purchase_prob > 0.5 else 0,
            probability={
                "will_purchase": will_purchase_prob,
                "will_not_purchase": will_not_purchase_prob
            },
            endpoint_used="fallback"
        )
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Classification error: {str(e)}")

@app.get("/api/v1/models/status")
async def get_model_status():
    """Get status of deployed models"""
    return {
        "llm_models": {
            "base_model": {
                "status": "configured" if config.AZURE_OPENAI_ENDPOINT else "not_configured",
                "deployment": config.BASE_MODEL
            },
            "sft_model": {
                "status": "training" if config.SFT_MODEL != "your-sft-model-deployment" else "not_deployed",
                "deployment": config.SFT_MODEL
            },
            "dpo_model": {
                "status": "training" if config.DPO_MODEL != "your-dpo-model-deployment" else "not_deployed",
                "deployment": config.DPO_MODEL
            }
        },
        "ml_models": {
            "classification_model": {
                "status": "configured" if config.AZURE_ML_ENDPOINT else "not_configured",
                "endpoint": config.AZURE_ML_ENDPOINT
            }
        }
    }

@app.get("/api/v1/datasets/info")
async def get_dataset_info():
    """Get information about training datasets"""
    return {
        "sft_dataset": {
            "name": "Technical Q&A Dataset",
            "size": 2,
            "format": "JSONL",
            "description": "Supervised fine-tuning dataset with technical explanations",
            "file": "sft_training_data.jsonl"
        },
        "dpo_dataset": {
            "name": "Preference Optimization Dataset", 
            "size": 2,
            "format": "JSONL",
            "description": "Direct preference optimization with preferred/non-preferred pairs",
            "file": "dpo_training_data.jsonl"
        },
        "classification_dataset": {
            "name": "Customer Purchase Dataset",
            "size": 1000,
            "format": "CSV",
            "features": ["age", "income", "spending_score", "years_customer"],
            "target": "will_purchase",
            "file": "customer_data.csv"
        }
    }

@app.post("/api/v1/llm/generate-dataset")
async def generate_llm_dataset():
    """Generate sample datasets for LLM training"""
    
    # SFT Dataset
    sft_data = [
        {
            "messages": [
                {"role": "system", "content": "You are a helpful AI assistant that specializes in technical explanations."},
                {"role": "user", "content": "What is machine learning?"},
                {"role": "assistant", "content": "Machine learning is a subset of artificial intelligence that enables computers to learn and make decisions from data without being explicitly programmed for every task."}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "You are a helpful AI assistant that specializes in technical explanations."},
                {"role": "user", "content": "Explain neural networks simply."},
                {"role": "assistant", "content": "Neural networks are computing systems inspired by biological neural networks. They consist of interconnected nodes (neurons) that process information and learn patterns from data through training."}
            ]
        }
    ]
    
    # DPO Dataset
    dpo_data = [
        {
            "input": {
                "messages": [
                    {"role": "system", "content": "You are a helpful AI assistant."},
                    {"role": "user", "content": "Explain quantum computing."}
                ]
            },
            "preferred_output": [
                {"role": "assistant", "content": "Quantum computing leverages quantum mechanical phenomena like superposition and entanglement to process information in ways that classical computers cannot, potentially solving certain complex problems exponentially faster."}
            ],
            "non_preferred_output": [
                {"role": "assistant", "content": "Quantum computing is just really fast computing with quantum stuff."}
            ]
        },
        {
            "input": {
                "messages": [
                    {"role": "system", "content": "You are a helpful AI assistant."},
                    {"role": "user", "content": "What is artificial intelligence?"}
                ]
            },
            "preferred_output": [
                {"role": "assistant", "content": "Artificial Intelligence (AI) refers to the simulation of human intelligence in machines that are programmed to think, learn, and make decisions. It encompasses various techniques including machine learning, deep learning, and natural language processing."}
            ],
            "non_preferred_output": [
                {"role": "assistant", "content": "AI is when computers are smart like humans."}
            ]
        }
    ]
    
    try:
        # Save datasets
        with open('sft_training_data.jsonl', 'w') as f:
            for item in sft_data:
                f.write(json.dumps(item) + '\n')
        
        with open('dpo_training_data.jsonl', 'w') as f:
            for item in dpo_data:
                f.write(json.dumps(item) + '\n')
        
        return {
            "message": "Datasets generated successfully",
            "files": {
                "sft_dataset": "sft_training_data.jsonl",
                "dpo_dataset": "dpo_training_data.jsonl"
            },
            "sft_samples": len(sft_data),
            "dpo_samples": len(dpo_data)
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Dataset generation error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app, 
        host=config.FASTAPI_HOST, 
        port=config.FASTAPI_PORT,
        debug=config.DEBUG
    )