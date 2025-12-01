# Phishing Email Detection System

A machine learning-powered system to detect phishing emails using TF-IDF and Logistic Regression.

## Features

- Train a model on email text to detect phishing attempts
- Command-line interface for classifying individual emails
- Web-based UI using Streamlit for interactive classification
- High recall to minimize false negatives (missing actual phishing emails)
- Risk scoring system
- Advanced visualization and analytics
- Enhanced security recommendations

## Requirements

- Python 3.9+
- Dependencies listed in [requirements.txt](file:///c:/Users/keert/OneDrive/Desktop/proj/phishingdetection/requirements.txt)

## Installation

1. Clone or download this repository
2. Install the required packages:
   ```
   pip install -r requirements.txt
   ```

## Usage

### 1. Training the Model

Train the model on the built-in sample dataset:
```bash
python train_phishing.py
```

To train on your own CSV dataset (must have `text` and `label` columns):
```bash
python train_phishing.py --dataset path/to/your/dataset.csv
```

### 2. Classifying Emails via Command Line

Classify a single email provided as an argument:
```bash
python classify_email.py -t "Your email text here"
```

For detailed analysis with risk scoring:
```bash
python classify_email.py -t "Your email text here" -v
```

Or paste email text via stdin:
```bash
python classify_email.py
# Then paste your email and press Ctrl+D (or Ctrl+Z on Windows)
```

### 3. Using the Web Interface

Run the Streamlit app:
```bash
streamlit run app_streamlit.py
```

Then open your browser to the provided URL to use the web interface.

## Enhanced UI/UX Features

### Web Interface Improvements
- **Modern Card-Based Design**: Gradient backgrounds with hover effects
- **Advanced Visualization**: Dual-panel confidence charts with risk meter
- **Key Factors Analysis**: Shows top contributing words with weights
- **Enhanced Recommendations**: Grid-based layout with icons and detailed guidance
- **Responsive Layout**: Adapts to different screen sizes

### Command-Line Interface
- **Formatted Output**: Professional-looking results with borders and icons
- **Visual Risk Meter**: ASCII-based risk visualization
- **Enhanced Recommendations**: Tree-structured security guidance with emojis
- **Structured Information**: Clear hierarchy of results and analysis

## Model Details

The model uses a pipeline consisting of:
1. **TF-IDF Vectorizer**: Converts text to numerical features with bi-grams enabled and max 5000 features
2. **Logistic Regression**: Classifier with high recall for phishing detection

## Output Format

- **Labels**: `PHISHING` or `SAFE`
- **Probabilities**: Confidence scores for both classes
- **Risk Score**: Numerical score from 0-100
- **Risk Level**: Categorical risk assessment

Example output:
```
============================================================
📧 PHISHING EMAIL DETECTION RESULTS
============================================================
✅ PREDICTION: SAFE
📊 Confidence: 53.8%
🔢 Risk Score: 46/100 (Medium Risk)
Risk Meter: [█████████░░░░░░░░░░░░░░░] 46%

📈 Detailed Probabilities:
   SAFE: 0.5377, PHISHING: 0.4623

✅ BEST SECURITY PRACTICES:
  ┌─ 🔍 VERIFY SENDER ADDRESS
  │    Look for misspellings or unusual domains that mimic legitimate companies
  ├─ 🔗 HOVER OVER LINKS
  │    Preview destination URLs before clicking. Beware of shortened URLs
  ├─ 📎 BE CAUTIOUS WITH ATTACHMENTS
  │    Even from known contacts - their accounts may be compromised
  ├─ 🧠 TRUST YOUR INSTINCTS
  │    If it feels off, verify through other channels
  └─ 🔄 KEEP SOFTWARE UPDATED
       Protect against known vulnerabilities with latest security patches
```

## Understanding Risk Levels

- **Critical Risk (80-100)**: High confidence phishing, immediate action required
- **High Risk (60-79)**: Likely phishing, exercise extreme caution
- **Medium Risk (40-59)**: Possible phishing, verify before acting
- **Low Risk (20-39)**: Unlikely phishing but some suspicious elements
- **Minimal Risk (0-19)**: Very unlikely to be phishing