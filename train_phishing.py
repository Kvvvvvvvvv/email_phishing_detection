# train_phishing.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, roc_auc_score, roc_curve
import joblib
import argparse
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def load_dataset(file_path=None):
    """Load dataset from CSV file or use sample data"""
    if file_path:
        # Load from CSV file
        df = pd.read_csv(file_path)
        # Ensure required columns exist
        if 'text' not in df.columns or 'label' not in df.columns:
            raise ValueError("CSV file must contain 'text' and 'label' columns")
        return df
    else:
        # Small sample dataset (replace/expand with real dataset like the "phishing dataset" from kaggle)
        data = [
            ("Your account has been compromised. Click here to reset your password: http://evil.example", 1),
            ("Please verify your account immediately by clicking the link below", 1),
            ("Meeting notes for today's scrum attached. Let me know your thoughts.", 0),
            ("Invoice for your recent purchase attached. Thank you for shopping with us", 0),
            ("Urgent: Your mailbox is full. Update now to avoid suspension http://phish.example", 1),
            ("Lunch tomorrow? 1 PM works for me.", 0),
            ("You received a secure message from Bank. Please sign in: http://bank.example", 1),
            ("Weekly report attached. Great job everyone!", 0),
            ("Win a $1000 gift card! Click now to claim your prize!", 1),
            ("Can you review this document and send me your feedback?", 0),
            ("FREE MONEY! Act now before it's gone! http://free.example", 1),
            ("Thanks for joining our meeting yesterday. Here are the minutes.", 0),
            ("WARNING: Suspicious activity detected on your account. Verify now.", 1),
            ("Let's schedule a coffee catchup this week.", 0),
            ("Confirm your payment information to avoid service interruption", 1),
            ("Happy birthday! Hope you have a great day.", 0),
            ("URGENT: Your PayPal account will be suspended. Verify immediately.", 1),
            ("Project proposal attached for your review.", 0),
            ("CONGRATULATIONS! You've won a lottery. Claim your prize now!", 1),
            ("Please find the quarterly report attached.", 0),
            ("Alert: Login attempt from unknown device. Secure your account.", 1),
            ("Conference call minutes from yesterday's meeting.", 0),
            ("FINAL NOTICE: Your subscription will be canceled. Renew now!", 1),
            ("Team building event this Friday. RSVP inside.", 0),
            ("Verify your Apple ID credentials to prevent deactivation.", 1),
            ("REMINDER: Performance review due next week.", 0),
            ("ACT NOW: Limited time offer. Exclusive deal for you!", 1),
            ("Updated company policies attached for your reference.", 0),
            ("SUSPICIOUS ACTIVITY: Unusual transactions detected.", 1),
            ("Invitation to webinar: Advanced Machine Learning Techniques.", 0)
        ]
        return pd.DataFrame(data, columns=["text", "label"])

def plot_confusion_matrix(y_true, y_pred, classes):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title('Confusion Matrix')
    plt.tight_layout()
    return fig

def plot_roc_curve(y_true, y_probs):
    """Plot ROC curve"""
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    auc_score = roc_auc_score(y_true, y_probs)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc_score:.2f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('Receiver Operating Characteristic (ROC) Curve')
    ax.legend(loc="lower right")
    plt.tight_layout()
    return fig

def train_model(df):
    """Train the phishing detection model"""
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.3, random_state=42, stratify=df["label"]
    )

    # Pipeline: TF-IDF + Logistic Regression
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=5000)),
        ("clf", LogisticRegression(max_iter=1000, random_state=42))
    ])

    pipeline.fit(X_train, y_train)

    # Evaluate
    preds = pipeline.predict(X_test)
    probs = pipeline.predict_proba(X_test)[:, 1]  # Probabilities for positive class
    
    accuracy = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, output_dict=True)
    
    # Print detailed metrics
    print(f"Accuracy: {accuracy:.4f}")
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, preds))
    
    # Additional metrics
    try:
        auc_score = roc_auc_score(y_test, probs)
        print(f"\nROC AUC Score: {auc_score:.4f}")
    except:
        auc_score = None
        print("\nROC AUC Score: Could not compute (requires both classes in test set)")
    
    # Confusion matrix
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, preds)
    print(cm)
    
    # Feature analysis
    print("\nModel Analysis:")
    print(f"Number of features used: {len(pipeline.named_steps['tfidf'].get_feature_names_out())}")
    print(f"Vocabulary size: {len(pipeline.named_steps['tfidf'].vocabulary_)}")
    
    return pipeline, X_test, y_test, preds, probs, report

def save_model(model, filepath="phishing_model.joblib"):
    """Save the trained model"""
    joblib.dump(model, filepath)
    print(f"\nSaved model to {filepath}")

def main():
    parser = argparse.ArgumentParser(description="Train a phishing email detection model")
    parser.add_argument("--dataset", "-d", help="Path to CSV dataset file", required=False)
    parser.add_argument("--analytics", "-a", action="store_true", help="Generate detailed analytics plots")
    args = parser.parse_args()
    
    # Load dataset
    df = load_dataset(args.dataset)
    print(f"Loaded dataset with {len(df)} samples")
    print(f"Label distribution:\n{df['label'].value_counts()}")
    
    # Train model
    model, X_test, y_test, preds, probs, report = train_model(df)
    
    # Generate analytics plots if requested
    if args.analytics:
        print("\nGenerating analytics plots...")
        
        # Confusion matrix
        cm_fig = plot_confusion_matrix(y_test, preds, ['Safe', 'Phishing'])
        cm_fig.savefig('confusion_matrix.png')
        print("Confusion matrix saved as 'confusion_matrix.png'")
        
        # ROC curve (if possible)
        try:
            roc_fig = plot_roc_curve(y_test, probs)
            roc_fig.savefig('roc_curve.png')
            print("ROC curve saved as 'roc_curve.png'")
        except Exception as e:
            print(f"Could not generate ROC curve: {e}")
    
    # Save model
    save_model(model)

if __name__ == "__main__":
    main()