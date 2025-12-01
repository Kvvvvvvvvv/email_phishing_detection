# classify_email.py
import joblib
import sys
import argparse

MODEL_PATH = "phishing_model.joblib"

def load_model(path=MODEL_PATH):
    """Load the trained model from disk"""
    return joblib.load(path)

def classify_text(text, model):
    """Classify a single email text"""
    pred = model.predict([text])[0]
    probs = model.predict_proba([text])[0]
    return pred, probs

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
        return "Critical Risk"
    elif score >= 60:
        return "High Risk"
    elif score >= 40:
        return "Medium Risk"
    elif score >= 20:
        return "Low Risk"
    else:
        return "Minimal Risk"

def print_risk_meter(phish_prob):
    """Print an ASCII risk meter"""
    # Create a simple visual meter
    segments = 20
    phish_segments = int(phish_prob * segments)
    safe_segments = segments - phish_segments
    
    meter = "[" + "█" * phish_segments + "░" * safe_segments + "]"
    percentage = int(phish_prob * 100)
    
    print(f"Risk Meter: {meter} {percentage}%")

def print_enhanced_recommendations(label):
    """Print enhanced recommendations based on classification"""
    if label == 1:
        print("\n🚨 CRITICAL SECURITY ACTIONS REQUIRED:")
        print("  ┌─ ❌ DO NOT CLICK ANY LINKS")
        print("  │    Phishing emails often redirect to fake websites designed to steal your information")
        print("  ├─ ❌ DO NOT DOWNLOAD ATTACHMENTS")
        print("  │    They may contain malware that can compromise your device")
        print("  ├─ ❌ DO NOT PROVIDE PERSONAL INFORMATION")
        print("  │    Legitimate organizations will never ask for passwords or sensitive data via email")
        print("  ├─ 📞 CONTACT ORGANIZATION DIRECTLY")
        print("  │    Use official phone numbers/websites - don't reply to the email")
        print("  └─ 🗑️  DELETE THIS EMAIL IMMEDIATELY")
        print("       Prevent accidental interaction later")
    else:
        print("\n✅ BEST SECURITY PRACTICES:")
        print("  ┌─ 🔍 VERIFY SENDER ADDRESS")
        print("  │    Look for misspellings or unusual domains that mimic legitimate companies")
        print("  ├─ 🔗 HOVER OVER LINKS")
        print("  │    Preview destination URLs before clicking. Beware of shortened URLs")
        print("  ├─ 📎 BE CAUTIOUS WITH ATTACHMENTS")
        print("  │    Even from known contacts - their accounts may be compromised")
        print("  ├─ 🧠 TRUST YOUR INSTINCTS")
        print("  │    If it feels off, verify through other channels")
        print("  └─ 🔄 KEEP SOFTWARE UPDATED")
        print("       Protect against known vulnerabilities with latest security patches")

def main():
    parser = argparse.ArgumentParser(description="Classify an email as phishing or safe.")
    parser.add_argument("-t", "--text", help="Email text to classify", required=False)
    parser.add_argument("-v", "--verbose", action="store_true", help="Show detailed analysis")
    args = parser.parse_args()

    # Load the trained model
    try:
        model = load_model()
    except FileNotFoundError:
        print(f"Error: Model file '{MODEL_PATH}' not found. Please train the model first using train_phishing.py")
        sys.exit(1)
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

    # Get email text either from command line argument or stdin
    if args.text:
        email = args.text
    else:
        print("Paste the email text and then press Ctrl+D (or Ctrl+Z on Windows) to classify:")
        email = sys.stdin.read().strip()
        
        # Check if input is empty
        if not email:
            print("No email text provided. Exiting.")
            sys.exit(1)

    # Classify the email
    try:
        label, probs = classify_text(email, model)
        
        # Calculate risk metrics
        risk_score = calculate_risk_score(probs[1])
        risk_level = get_risk_level(risk_score)
        
        # Print results header
        print("\n" + "="*60)
        print("📧 PHISHING EMAIL DETECTION RESULTS")
        print("="*60)
        
        # Main classification result
        if label == 1:
            print(f"🚨 PREDICTION: {pretty_label(label)}")
        else:
            print(f"✅ PREDICTION: {pretty_label(label)}")
            
        print(f"📊 Confidence: {max(probs)*100:.1f}%")
        print(f"🔢 Risk Score: {risk_score}/100 ({risk_level})")
        
        # Visual risk meter
        print_risk_meter(probs[1])
        
        # Detailed probabilities
        print(f"\n📈 Detailed Probabilities:")
        print(f"   {format_probabilities(probs)}")
        
        # Enhanced recommendations
        print_enhanced_recommendations(label)
        
        # Verbose output
        if args.verbose:
            print("\n" + "-"*60)
            print("🔍 DETAILED ANALYSIS")
            print("-"*60)
            if label == 1:
                print("⚠️  This email exhibits characteristics commonly found in phishing attempts.")
                print("   Recommendation: Do not click links or download attachments.")
            else:
                print("✅ This email does not show signs of phishing based on our analysis.")
                print("   Note: Always exercise caution with unsolicited emails.")
                
            print(f"\n💡 INTERPRETATION:")
            print("   Higher confidence scores indicate more certainty in the prediction.")
            print("   Risk scores closer to 100 suggest a higher likelihood of phishing.")
            
    except Exception as e:
        print(f"Error during classification: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()