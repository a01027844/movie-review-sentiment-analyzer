import streamlit as st
import time
import torch
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import AutoTokenizer, AutoModelForCausalLM

# Load model and tokenizer (cache them)
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B")
    return tokenizer, model

def zero_shot_analysis(review):
    """Zero-shot sentiment analysis using TextBlob and VADER"""
    start_time = time.time()
    
    # TextBlob analysis
    blob = TextBlob(review)
    textblob_polarity = blob.sentiment.polarity
    textblob_sentiment = "Positive" if textblob_polarity > 0 else "Negative" if textblob_polarity < 0 else "Neutral"
    textblob_confidence = abs(textblob_polarity)
    
    # VADER analysis
    analyzer = SentimentIntensityAnalyzer()
    vader_scores = analyzer.polarity_scores(review)
    vader_compound = vader_scores['compound']
    vader_sentiment = "Positive" if vader_compound > 0.05 else "Negative" if vader_compound < -0.05 else "Neutral"
    vader_confidence = abs(vader_compound)
    
    processing_time = time.time() - start_time
    
    return {
        'textblob': {
            'sentiment': textblob_sentiment,
            'confidence': textblob_confidence,
            'score': textblob_polarity
        },
        'vader': {
            'sentiment': vader_sentiment,
            'confidence': vader_confidence,
            'score': vader_compound
        },
        'processing_time': processing_time
    }

def few_shot_analysis(review, tokenizer, model):
    """Few-shot sentiment analysis using the transformer model"""
    start_time = time.time()
    
    # Few-shot prompt with examples
    prompt = f"""Classify movie reviews as positive or negative:

Review: "This movie was absolutely fantastic! Great acting and storyline."
Sentiment: Positive

Review: "Terrible movie, waste of time. Poor acting and boring plot."
Sentiment: Negative

Review: "One of the best films I've ever seen. Highly recommend!"
Sentiment: Positive

Review: "Disappointing and poorly made. Not worth watching."
Sentiment: Negative

Review: "{review}"
Sentiment:"""
    
    # Get token IDs for "Positive" and "Negative"
    positive_token = tokenizer.encode(" Positive")[0]
    negative_token = tokenizer.encode(" Negative")[0]
    
    # Generate prediction
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    final_logits = model(input_ids).logits[0, -1]
    
    # Compare logits for positive vs negative tokens
    positive_score = final_logits[positive_token].item()
    negative_score = final_logits[negative_token].item()
    
    if positive_score > negative_score:
        sentiment = "Positive"
        confidence = torch.softmax(torch.tensor([positive_score, negative_score]), dim=0)[0].item()
    else:
        sentiment = "Negative"
        confidence = torch.softmax(torch.tensor([positive_score, negative_score]), dim=0)[1].item()
    
    processing_time = time.time() - start_time
    
    return {
        'sentiment': sentiment,
        'confidence': confidence,
        'positive_score': positive_score,
        'negative_score': negative_score,
        'processing_time': processing_time
    }

# Streamlit App
def main():
    st.set_page_config(
        page_title="Movie Review Sentiment Analyzer",
        page_icon="🎬",
        layout="wide"
    )
    
    st.title("🎬 Movie Review Sentiment Analyzer")
    st.markdown("Analyze movie reviews using zero-shot and few-shot approaches")
    
    # Load model
    tokenizer, model = load_model()
    
    # Input section
    st.subheader("📝 Enter Movie Review")
    
    sample_review = "This movie was absolutely incredible! The acting was superb and the plot kept me on the edge of my seat throughout the entire film."
    
    review_text = st.text_area(
        "Movie Review:",
        placeholder=sample_review,
        height=100,
        help="Enter an English movie review to analyze its sentiment"
    )
    
    # Buttons
    col1, col2 = st.columns([1, 4])
    
    with col1:
        analyze_button = st.button("🔍 Analyze Sentiment", type="primary")
    
    with col2:
        if st.button("🗑️ Clear"):
            st.rerun()
    
    # Analysis section
    if analyze_button and review_text.strip():
        with st.spinner("Analyzing sentiment..."):
            # Get results
            zero_shot_results = zero_shot_analysis(review_text)
            few_shot_results = few_shot_analysis(review_text, tokenizer, model)
        
        st.subheader("📊 Analysis Results")
        
        # Two-column layout for results
        left_col, right_col = st.columns(2)
        
        # Left column: Zero-shot results
        with left_col:
            st.markdown("### 🔧 Zero-Shot Classification")
            st.markdown("*Using pre-trained TextBlob and VADER models*")
            
            # TextBlob results
            st.markdown("**TextBlob Analysis:**")
            textblob_color = "green" if zero_shot_results['textblob']['sentiment'] == "Positive" else "red"
            st.markdown(f"- **Sentiment:** :{textblob_color}[{zero_shot_results['textblob']['sentiment']}]")
            st.markdown(f"- **Confidence:** {zero_shot_results['textblob']['confidence']:.3f}")
            st.markdown(f"- **Score:** {zero_shot_results['textblob']['score']:.3f}")
            
            # VADER results
            st.markdown("**VADER Analysis:**")
            vader_color = "green" if zero_shot_results['vader']['sentiment'] == "Positive" else "red"
            st.markdown(f"- **Sentiment:** :{vader_color}[{zero_shot_results['vader']['sentiment']}]")
            st.markdown(f"- **Confidence:** {zero_shot_results['vader']['confidence']:.3f}")
            st.markdown(f"- **Score:** {zero_shot_results['vader']['score']:.3f}")
            
            st.markdown(f"⏱️ **Processing Time:** {zero_shot_results['processing_time']:.3f}s")
        
        # Right column: Few-shot results
        with right_col:
            st.markdown("### 🎯 Few-Shot Classification")
            st.markdown("*Using Qwen model with example prompts*")
            
            sentiment_color = "green" if few_shot_results['sentiment'] == "Positive" else "red"
            st.markdown(f"**Sentiment:** :{sentiment_color}[{few_shot_results['sentiment']}]")
            st.markdown(f"**Confidence:** {few_shot_results['confidence']:.3f}")
            
            # Show detailed scores
            st.markdown("**Detailed Scores:**")
            st.markdown(f"- Positive Score: {few_shot_results['positive_score']:.3f}")
            st.markdown(f"- Negative Score: {few_shot_results['negative_score']:.3f}")
            
            st.markdown(f"⏱️ **Processing Time:** {few_shot_results['processing_time']:.3f}s")
        
        # Comparison summary
        st.subheader("📈 Comparison Summary")
        
        # Create comparison table
        comparison_data = {
            "Method": ["TextBlob", "VADER", "Few-Shot (Qwen)"],
            "Sentiment": [
                zero_shot_results['textblob']['sentiment'],
                zero_shot_results['vader']['sentiment'],
                few_shot_results['sentiment']
            ],
            "Confidence": [
                f"{zero_shot_results['textblob']['confidence']:.3f}",
                f"{zero_shot_results['vader']['confidence']:.3f}",
                f"{few_shot_results['confidence']:.3f}"
            ],
            "Processing Time (s)": [
                f"{zero_shot_results['processing_time']:.3f}",
                f"{zero_shot_results['processing_time']:.3f}",
                f"{few_shot_results['processing_time']:.3f}"
            ]
        }
        
        st.table(comparison_data)
    
    elif analyze_button and not review_text.strip():
        st.warning("⚠️ Please enter a movie review to analyze!")
    
    # Sidebar with information
    with st.sidebar:
        st.markdown("## ℹ️ About")
        st.markdown("""
        This app compares different sentiment analysis approaches:
        
        **Zero-Shot:**
        - TextBlob: Rule-based sentiment analysis
        - VADER: Lexicon and rule-based tool
        
        **Few-Shot:**
        - Qwen-2-0.5B: Transformer model with examples
        
        **How to use:**
        1. Enter a movie review
        2. Click 'Analyze Sentiment'
        3. Compare results from different methods
        """)
        
        st.markdown("## 🎯 Tips")
        st.markdown("""
        - Try reviews with clear positive/negative language
        - Compare how different methods handle sarcasm
        - Notice processing time differences
        """)

if __name__ == "__main__":
    main()
