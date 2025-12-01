# app_streamlit.py
import streamlit as st
import joblib
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

MODEL_PATH = "phishing_model.joblib"

@st.cache_resource
def load_model():
    """Load the trained model with caching"""
    try:
        return joblib.load(MODEL_PATH)
    except FileNotFoundError:
        st.error(f"Model file '{MODEL_PATH}' not found. Please train the model first using train_phishing.py")
        st.stop()
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()

def pretty_label(label):
    """Convert numeric label to readable format"""
    return "PHISHING" if label == 1 else "SAFE"

def format_probabilities(probs):
    """Format probability scores for display"""
    return f"SAFE: {probs[0]:.4f}, PHISHING: {probs[1]:.4f}"

def calculate_risk_score(prob_phishing):
    """Calculate a risk score from 0-100"""
    return int(prob_phishing * 100)

def get_risk_level(score):
    """Convert risk score to level"""
    if score >= 80:
        return "Critical Risk", "🔴"
    elif score >= 60:
        return "High Risk", "🟠"
    elif score >= 40:
        return "Medium Risk", "🟡"
    elif score >= 20:
        return "Low Risk", "🟢"
    else:
        return "Minimal Risk", "🔵"

def analyze_text_features(text, model):
    """Analyze text features and provide detailed metrics"""
    try:
        # Get TF-IDF feature names and weights
        feature_names = model.named_steps['tfidf'].get_feature_names_out()
        tfidf_matrix = model.named_steps['tfidf'].transform([text])
        
        # Get feature weights
        feature_scores = tfidf_matrix.toarray()[0]
        
        # Combine features and scores, filter out zeros, and sort
        features_and_scores = [(feature_names[i], feature_scores[i]) for i in range(len(feature_names)) if feature_scores[i] > 0]
        features_and_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Get top 5 features
        top_features_data = features_and_scores[:5] if len(features_and_scores) > 0 else []
        
        # Convert to DataFrame
        if top_features_data:
            feature_list, score_list = zip(*top_features_data)
            top_features = pd.DataFrame({
                'feature': list(feature_list),
                'score': list(score_list)
            })
        else:
            top_features = pd.DataFrame({'feature': pd.Series([], dtype='str'), 'score': pd.Series([], dtype='float')})
        
        return top_features
    except Exception:
        return pd.DataFrame({'feature': pd.Series([], dtype='str'), 'score': pd.Series([], dtype='float')})

def plot_probability_chart(probs):
    """Create an advanced probability distribution chart"""
    fig, ax = plt.subplots(figsize=(10, 3))
    classes = ['SAFE', 'PHISHING']
    probabilities = [probs[0], probs[1]]
    
    # Create gradient bars
    bars = ax.bar(classes, probabilities, color=['#4CAF50', '#F44336'])
    
    # Add value labels on bars
    for bar, prob in zip(bars, probabilities):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{prob:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Style improvements
    ax.set_ylabel('Probability', fontsize=12, fontweight='bold')
    ax.set_title('Prediction Confidence Distribution', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.1)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.yaxis.grid(True, linestyle='--', alpha=0.7)
    
    # Add percentage labels
    ax.set_yticklabels([f'{int(x*100)}%' for x in ax.get_yticks()])
    
    plt.tight_layout()
    return fig

def plot_advanced_confidence_chart(probs):
    """Create an advanced confidence meter visualization"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Dial-style visualization
    ax1.set_xlim(-1.2, 1.2)
    ax1.set_ylim(-1.2, 1.2)
    ax1.axis('off')
    
    # Draw dial background
    dial_angles = np.linspace(np.pi, 2*np.pi, 100)
    dial_x = np.cos(dial_angles)
    dial_y = np.sin(dial_angles)
    ax1.plot(dial_x, dial_y, 'k-', linewidth=2)
    
    # Draw tick marks
    for i in range(0, 11):
        angle = np.pi + i * (np.pi / 10)
        x_inner, y_inner = 0.9 * np.cos(angle), 0.9 * np.sin(angle)
        x_outer, y_outer = 1.0 * np.cos(angle), 1.0 * np.sin(angle)
        ax1.plot([x_inner, x_outer], [y_inner, y_outer], 'k-', linewidth=1)
        
        # Add labels
        if i % 2 == 0:
            x_label, y_label = 1.05 * np.cos(angle), 1.05 * np.sin(angle)
            ax1.text(x_label, y_label, str(i*10), ha='center', va='center', fontsize=8)
    
    # Draw needle
    phish_prob = probs[1]
    needle_angle = np.pi + phish_prob * np.pi
    needle_x, needle_y = 0.7 * np.cos(needle_angle), 0.7 * np.sin(needle_angle)
    ax1.plot([0, needle_x], [0, needle_y], 'r-', linewidth=3)
    ax1.plot(0, 0, 'ro', markersize=8)
    
    # Add label
    ax1.text(0, -1.1, 'Phishing Risk Meter', ha='center', va='center', fontsize=12, fontweight='bold')
    ax1.text(0, -0.8, f'{phish_prob:.1%}', ha='center', va='center', fontsize=14, fontweight='bold', color='red')
    
    # Bar chart with gradient
    classes = ['SAFE', 'PHISHING']
    probabilities = [probs[0], probs[1]]
    colors = ['#4CAF50', '#F44336']
    
    bars = ax2.bar(classes, probabilities, color=colors)
    ax2.set_ylabel('Probability', fontsize=12, fontweight='bold')
    ax2.set_title('Confidence Distribution', fontsize=14, fontweight='bold')
    ax2.set_ylim(0, 1)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    # Add value labels
    for bar, prob in zip(bars, probabilities):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{prob:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    return fig

def main():
    st.set_page_config(page_title="Phishing Email Detector", layout="centered", page_icon="📧")
    
    # Custom CSS for better styling
    st.markdown("""
    <style>
    .metric-card {
        border-radius: 15px;
        padding: 20px;
        margin: 15px 0;
        box-shadow: 0 6px 12px rgba(0,0,0,0.15);
        transition: transform 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-5px);
    }
    .phishing-card {
        background: linear-gradient(135deg, #ffebee 0%, #ffcdd2 100%);
        border-left: 6px solid #f44336;
    }
    .safe-card {
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        border-left: 6px solid #4caf50;
    }
    .analysis-card {
        background: linear-gradient(135deg, #fafafa 0%, #eeeeee 100%);
        border-left: 6px solid #2196f3;
    }
    .recommendations-card {
        background: linear-gradient(135deg, #fff8e1 0%, #ffecb3 100%);
        border-left: 6px solid #ffa000;
        border-radius: 15px;
        padding: 25px;
    }
    .confidence-header {
        text-align: center;
        color: #333;
        margin-bottom: 10px;
    }
    .recommendation-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
        gap: 20px;
        margin-top: 20px;
    }
    .recommendation-item {
        background: rgba(255, 255, 255, 0.8);
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .recommendation-item:hover {
        transform: translateY(-3px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.15);
    }
    .recommendation-header {
        display: flex;
        align-items: center;
        margin-bottom: 15px;
    }
    .recommendation-icon {
        font-size: 28px;
        margin-right: 15px;
        width: 40px;
        height: 40px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: #ffa000;
        color: white;
        border-radius: 50%;
    }
    .recommendation-title {
        font-weight: bold;
        font-size: 18px;
        color: #333;
    }
    .recommendation-text {
        font-size: 16px;
        line-height: 1.6;
        color: #444;
    }
    .recommendations-title {
        color: #333;
        font-size: 22px;
        font-weight: bold;
        margin-bottom: 20px;
        text-align: center;
        padding-bottom: 15px;
        border-bottom: 2px solid #ffa000;
    }
    .phishing-alert {
        background: linear-gradient(135deg, #ffcdd2 0%, #ef9a9a 100%);
        border-left: 6px solid #d32f2f;
    }
    .safe-practices {
        background: linear-gradient(135deg, #c8e6c9 0%, #a5d6a7 100%);
        border-left: 6px solid #388e3c;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.title("📧 Phishing Email Detector")
    st.markdown("Detect whether an email is phishing or legitimate using machine learning")
    
    # Load model
    model = load_model()
    
    # Email input
    st.subheader("Enter Email Content")
    text = st.text_area("Paste email text here:", height=200, 
                       placeholder="Copy and paste the email content you want to analyze...")
    
    # Classification button
    if st.button("🔍 Classify Email", type="primary", use_container_width=True):
        if not text.strip():
            st.warning("⚠️ Please enter some email text to classify.")
        else:
            try:
                with st.spinner("Analyzing email..."):
                    # Classify the email
                    pred = model.predict([text])[0]
                    probs = model.predict_proba([text])[0]
                    
                    # Calculate metrics
                    risk_score = calculate_risk_score(probs[1])
                    risk_level, risk_icon = get_risk_level(risk_score)
                    
                    # Analyze features
                    top_features = analyze_text_features(text, model)
                
                # Display results with enhanced UI
                st.subheader("🔐 Classification Results")
                if pred == 1:
                    st.markdown(f'<div class="metric-card phishing-card"><h2>🚨 {risk_icon} PHISHING DETECTED</h2><h3>Risk Level: {risk_level}</h3><p style="font-size:20px;font-weight:bold;">Risk Score: {risk_score}/100</p></div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="metric-card safe-card"><h2>✅ {risk_icon} SAFE EMAIL</h2><h3>Risk Level: {risk_level}</h3><p style="font-size:20px;font-weight:bold;">Risk Score: {risk_score}/100</p></div>', unsafe_allow_html=True)
                
                # Advanced confidence visualization
                st.subheader("📊 Prediction Confidence")
                st.markdown('<div class="confidence-header"><h4>Advanced Risk Assessment</h4></div>', unsafe_allow_html=True)
                conf_fig = plot_advanced_confidence_chart(probs)
                st.pyplot(conf_fig)
                
                st.info(f"**Probabilities:** {format_probabilities(probs)}")
                
                # Feature analysis
                if not top_features.empty:
                    st.subheader("🔍 Key Factors")
                    st.markdown('<div class="metric-card analysis-card">', unsafe_allow_html=True)
                    st.markdown("<h4>These words/phrases contributed most to the classification:</h4>", unsafe_allow_html=True)
                    for _, row in top_features.iterrows():
                        st.markdown(f"- **{row['feature']}** (weight: {row['score']:.4f})")
                    st.markdown('</div>', unsafe_allow_html=True)
                
                # Enhanced Recommendations with Grid Layout
                st.subheader("💡 Security Recommendations")
                
                if pred == 1:
                    st.markdown('<div class="metric-card recommendations-card phishing-alert">', unsafe_allow_html=True)
                    st.markdown('<div class="recommendations-title">🚨 Critical Security Actions Required</div>', unsafe_allow_html=True)
                    st.markdown("""
                    <div class="recommendation-grid">
                        <div class="recommendation-item">
                            <div class="recommendation-header">
                                <div class="recommendation-icon">❌</div>
                                <div class="recommendation-title">Do Not Click Links</div>
                            </div>
                            <div class="recommendation-text">
                                Phishing emails often redirect to fake websites designed to steal your information. 
                                Avoid clicking any links, even if they appear legitimate.
                            </div>
                        </div>
                        <div class="recommendation-item">
                            <div class="recommendation-header">
                                <div class="recommendation-icon">❌</div>
                                <div class="recommendation-title">Avoid Attachments</div>
                            </div>
                            <div class="recommendation-text">
                                Attachments may contain malware that can compromise your device. 
                                Never download or open unexpected attachments.
                            </div>
                        </div>
                        <div class="recommendation-item">
                            <div class="recommendation-header">
                                <div class="recommendation-icon">❌</div>
                                <div class="recommendation-title">Protect Personal Info</div>
                            </div>
                            <div class="recommendation-text">
                                Legitimate organizations will never ask for passwords or sensitive data via email. 
                                Never provide personal information in response to an email.
                            </div>
                        </div>
                        <div class="recommendation-item">
                            <div class="recommendation-header">
                                <div class="recommendation-icon">📞</div>
                                <div class="recommendation-title">Contact Directly</div>
                            </div>
                            <div class="recommendation-text">
                                If you believe this is a mistake, contact the organization through official channels 
                                (phone number on their website) rather than replying to the email.
                            </div>
                        </div>
                        <div class="recommendation-item">
                            <div class="recommendation-header">
                                <div class="recommendation-icon">🗑️</div>
                                <div class="recommendation-title">Delete Immediately</div>
                            </div>
                            <div class="recommendation-text">
                                Delete this email immediately after taking necessary actions to prevent 
                                accidental interaction later. Consider reporting it as spam.
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="metric-card recommendations-card safe-practices">', unsafe_allow_html=True)
                    st.markdown('<div class="recommendations-title">✅ Best Security Practices</div>', unsafe_allow_html=True)
                    st.markdown("""
                    <div class="recommendation-grid">
                        <div class="recommendation-item">
                            <div class="recommendation-header">
                                <div class="recommendation-icon">🔍</div>
                                <div class="recommendation-title">Verify Senders</div>
                            </div>
                            <div class="recommendation-text">
                                Always verify the sender's email address. Look for slight misspellings or unusual domains 
                                that mimic legitimate companies. When in doubt, contact the organization directly.
                            </div>
                        </div>
                        <div class="recommendation-item">
                            <div class="recommendation-header">
                                <div class="recommendation-icon">🔗</div>
                                <div class="recommendation-title">Preview Links</div>
                            </div>
                            <div class="recommendation-text">
                                Hover over links to preview the destination URL before clicking. 
                                Be especially wary of shortened URLs or unexpected redirects.
                            </div>
                        </div>
                        <div class="recommendation-item">
                            <div class="recommendation-header">
                                <div class="recommendation-icon">📎</div>
                                <div class="recommendation-title">Handle Attachments Carefully</div>
                            </div>
                            <div class="recommendation-text">
                                Be cautious with unexpected attachments, even from known contacts. 
                                Their accounts may have been compromised. Scan attachments before opening.
                            </div>
                        </div>
                        <div class="recommendation-item">
                            <div class="recommendation-header">
                                <div class="recommendation-icon">🧠</div>
                                <div class="recommendation-title">Trust Your Instincts</div>
                            </div>
                            <div class="recommendation-text">
                                If something feels off about an email, it's better to be safe and verify through other channels. 
                                Phishers often create urgency or fear to prompt quick action.
                            </div>
                        </div>
                        <div class="recommendation-item">
                            <div class="recommendation-header">
                                <div class="recommendation-icon">🔄</div>
                                <div class="recommendation-title">Keep Software Updated</div>
                            </div>
                            <div class="recommendation-text">
                                Keep your operating system, browser, and security software updated with the latest patches 
                                to protect against known vulnerabilities and exploits.
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)
                    
            except Exception as e:
                st.error(f"Error during classification: {e}")

if __name__ == "__main__":
    main()