import streamlit as st
import requests
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Configuration
FASTAPI_BASE_URL = "http://localhost:8000"  # Update with your FastAPI URL
AZURE_ML_ENDPOINT = "https://your-endpoint.region.inference.ml.azure.com/score"
AZURE_ML_API_KEY = "your-api-key"

st.set_page_config(
    page_title="Azure AI Demo",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

def main():
    st.title("🤖 Azure AI Studio Demo")
    st.markdown("Complete demo of Azure AI Studio LLM Fine-tuning and Azure ML Classification")
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    app_mode = st.sidebar.selectbox(
        "Choose the application:",
        ["LLM Chat Interface", "Classification Predictor", "Model Comparison"]
    )
    
    if app_mode == "LLM Chat Interface":
        llm_chat_interface()
    elif app_mode == "Classification Predictor":
        classification_interface()
    elif app_mode == "Model Comparison":
        model_comparison_interface()

def llm_chat_interface():
    """Interface for testing fine-tuned LLM"""
    st.header("🤖 Fine-tuned LLM Chat")
    st.markdown("Test your SFT and DPO fine-tuned models")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("SFT Model")
        model_type = st.selectbox("Select Model Type:", ["Base Model", "SFT Model", "DPO Model"])
        
        # Chat interface
        if "sft_messages" not in st.session_state:
            st.session_state.sft_messages = []
        
        # Display chat history
        for message in st.session_state.sft_messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        # Chat input
        if prompt := st.chat_input("Ask me anything..."):
            # Add user message
            st.session_state.sft_messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Get AI response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = get_llm_response(prompt, model_type)
                    st.markdown(response)
                    st.session_state.sft_messages.append({"role": "assistant", "content": response})
    
    with col2:
        st.subheader("Model Performance Metrics")
        
        # Sample metrics (replace with real metrics from Azure)
        metrics_data = {
            "Model": ["Base Model", "SFT Model", "DPO Model"],
            "Accuracy": [0.75, 0.85, 0.92],
            "Coherence": [0.70, 0.82, 0.89],
            "Helpfulness": [0.72, 0.88, 0.94]
        }
        
        df_metrics = pd.DataFrame(metrics_data)
        
        # Create radar chart
        fig = go.Figure()
        
        for i, model in enumerate(df_metrics["Model"]):
            fig.add_trace(go.Scatterpolar(
                r=[df_metrics.iloc[i]["Accuracy"], 
                   df_metrics.iloc[i]["Coherence"], 
                   df_metrics.iloc[i]["Helpfulness"]],
                theta=["Accuracy", "Coherence", "Helpfulness"],
                fill='toself',
                name=model
            ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )),
            showlegend=True,
            title="Model Performance Comparison"
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Dataset information
        st.subheader("Training Dataset Info")
        st.markdown("""
        **SFT Dataset:**
        - 2 training examples
        - Technical Q&A format
        - System prompt: "You are a helpful AI assistant that specializes in technical explanations."
        
        **DPO Dataset:**
        - 2 preference pairs
        - Preferred vs non-preferred responses
        - Focus on detailed, informative answers
        """)

def classification_interface():
    """Interface for testing classification model"""
    st.header("📊 Customer Purchase Prediction")
    st.markdown("Predict whether a customer will make a purchase")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Customer Information")
        
        # Input fields
        age = st.slider("Age", 18, 80, 35)
        income = st.number_input("Annual Income ($)", 20000, 150000, 65000, step=1000)
        spending_score = st.slider("Spending Score (1-100)", 1, 100, 75)
        years_customer = st.slider("Years as Customer", 0, 20, 5)
        
        # Predict button
        if st.button("🔮 Predict Purchase Probability", type="primary"):
            customer_data = {
                "age": age,
                "income": income,
                "spending_score": spending_score,
                "years_customer": years_customer
            }
            
            with st.spinner("Making prediction..."):
                prediction = get_classification_prediction(customer_data)
                
                if prediction:
                    st.success("✅ Prediction Complete!")
                    
                    col_prob1, col_prob2 = st.columns(2)
                    
                    with col_prob1:
                        st.metric(
                            "Will Purchase", 
                            f"{prediction['probability']['will_purchase']:.1%}",
                            delta=f"{prediction['probability']['will_purchase'] - 0.5:.1%}"
                        )
                    
                    with col_prob2:
                        st.metric(
                            "Will Not Purchase", 
                            f"{prediction['probability']['will_not_purchase']:.1%}",
                            delta=f"{prediction['probability']['will_not_purchase'] - 0.5:.1%}"
                        )
                    
                    # Prediction visualization
                    prob_df = pd.DataFrame({
                        'Outcome': ['Will Purchase', 'Will Not Purchase'],
                        'Probability': [
                            prediction['probability']['will_purchase'],
                            prediction['probability']['will_not_purchase']
                        ]
                    })
                    
                    fig = px.bar(
                        prob_df, 
                        x='Outcome', 
                        y='Probability',
                        color='Probability',
                        color_continuous_scale='RdYlGn',
                        title="Purchase Probability"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.error("❌ Prediction failed. Please check your Azure ML endpoint.")
    
    with col2:
        st.subheader("Model Information")
        
        # Model stats
        st.info("""
        **Model Details:**
        - Algorithm: Random Forest
        - Features: Age, Income, Spending Score, Years as Customer
        - Training Accuracy: 85.3%
        - Dataset Size: 1,000 samples
        """)
        
        # Feature importance (mock data)
        feature_importance = {
            'spending_score': 0.35,
            'income': 0.30,
            'years_customer': 0.20,
            'age': 0.15
        }
        
        fig_importance = px.bar(
            x=list(feature_importance.keys()),
            y=list(feature_importance.values()),
            title="Feature Importance",
            labels={'x': 'Features', 'y': 'Importance'}
        )
        st.plotly_chart(fig_importance, use_container_width=True)
        
        # Sample data preview
        st.subheader("Sample Training Data")
        sample_data = pd.DataFrame({
            'age': [25, 45, 35, 55],
            'income': [40000, 75000, 60000, 90000],
            'spending_score': [60, 80, 70, 85],
            'years_customer': [2, 8, 5, 12],
            'will_purchase': [0, 1, 1, 1]
        })
        st.dataframe(sample_data, use_container_width=True)

def model_comparison_interface():
    """Interface for comparing model performance"""
    st.header("⚖️ Model Performance Comparison")
    st.markdown("Compare the performance of different Azure AI models")
    
    # Performance metrics comparison
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("LLM Models Comparison")
        
        llm_metrics = pd.DataFrame({
            'Model': ['Base GPT-4o', 'SFT Fine-tuned', 'DPO Fine-tuned'],
            'Accuracy': [0.75, 0.85, 0.92],
            'Response Time (ms)': [1200, 1100, 1050],
            'Cost per 1K tokens': [0.03, 0.045, 0.05],
            'Training Time (hours)': [0, 2, 4]
        })
        
        st.dataframe(llm_metrics, use_container_width=True)
        
        # Performance over training steps
        training_data = pd.DataFrame({
            'Step': range(0, 101, 10),
            'SFT Loss': [2.5, 2.2, 1.9, 1.7, 1.5, 1.3, 1.2, 1.1, 1.0, 0.95, 0.92],
            'DPO Reward': [0, 0.1, 0.2, 0.35, 0.5, 0.62, 0.71, 0.78, 0.83, 0.87, 0.89]
        })
        
        fig_training = px.line(
            training_data, 
            x='Step', 
            y=['SFT Loss', 'DPO Reward'],
            title="Training Progress",
            labels={'value': 'Metric Value', 'Step': 'Training Step'}
        )
        st.plotly_chart(fig_training, use_container_width=True)
    
    with col2:
        st.subheader("Classification Model Metrics")
        
        ml_metrics = pd.DataFrame({
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
            'Value': [0.853, 0.841, 0.865, 0.853],
            'Baseline': [0.720, 0.700, 0.750, 0.724]
        })
        
        fig_ml_metrics = px.bar(
            ml_metrics, 
            x='Metric', 
            y=['Value', 'Baseline'],
            title="Classification Performance vs Baseline",
            barmode='group'
        )
        st.plotly_chart(fig_ml_metrics, use_container_width=True)
        
        # Confusion matrix
        confusion_matrix = pd.DataFrame({
            'Predicted No': [45, 12],
            'Predicted Yes': [8, 135]
        }, index=['Actual No', 'Actual Yes'])
        
        st.subheader("Confusion Matrix")
        st.dataframe(confusion_matrix, use_container_width=True)
    
    # Cost analysis
    st.subheader("💰 Cost Analysis")
    
    cost_data = pd.DataFrame({
        'Service': ['Azure OpenAI (Base)', 'Fine-tuning (SFT)', 'Fine-tuning (DPO)', 'Azure ML Compute', 'Model Hosting'],
        'Monthly Cost ($)': [150, 75, 125, 200, 100],
        'Usage': ['1M tokens', '2 hours training', '4 hours training', '100 hours', '24/7 hosting']
    })
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig_cost = px.pie(
            cost_data, 
            values='Monthly Cost ($)', 
            names='Service',
            title="Monthly Cost Breakdown"
        )
        st.plotly_chart(fig_cost, use_container_width=True)
    
    with col2:
        st.dataframe(cost_data, use_container_width=True)

def get_llm_response(prompt, model_type):
    """Get response from LLM model"""
    try:
        # In a real implementation, this would call your Azure OpenAI endpoint
        # For demo purposes, we'll simulate responses
        
        responses = {
            "Base Model": f"This is a basic response to: {prompt}",
            "SFT Model": f"As a technical AI assistant, I can explain that {prompt.lower()} involves complex concepts that require detailed understanding...",
            "DPO Model": f"Based on my enhanced training with human preferences, {prompt.lower()} is best understood through a comprehensive approach that considers multiple perspectives and provides actionable insights..."
        }
        
        return responses.get(model_type, "Model response unavailable")
        
    except Exception as e:
        return f"Error: {str(e)}"

def get_classification_prediction(customer_data):
    """Get prediction from classification model"""
    try:
        # In a real implementation, this would call your Azure ML endpoint
        # For demo purposes, we'll simulate a prediction
        
        # Simple prediction logic for demo
        score = (
            (customer_data['income'] / 100000) * 0.3 + 
            (customer_data['spending_score'] / 100) * 0.4 + 
            (customer_data['years_customer'] / 20) * 0.2 +
            (customer_data['age'] / 80) * 0.1
        )
        
        will_purchase_prob = min(max(score, 0.1), 0.9)
        will_not_purchase_prob = 1 - will_purchase_prob
        
        return {
            "prediction": 1 if will_purchase_prob > 0.5 else 0,
            "probability": {
                "will_purchase": will_purchase_prob,
                "will_not_purchase": will_not_purchase_prob
            }
        }
        
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        return None

if __name__ == "__main__":
    main()