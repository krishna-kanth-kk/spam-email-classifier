"""
predict.py  –  Classify new emails/messages as Spam or Ham
============================================================
Usage:
    python predict.py                      # Interactive mode
    python predict.py --text "Win a prize now! Click here!"
"""

import argparse
import joblib
import os

MODEL_PATH = "saved_model/spam_classifier.pkl"

# ─── LOAD MODEL ───────────────────────────────────────────────────────────────

if not os.path.exists(MODEL_PATH):
    print("❌ Model not found. Please run train.py first.")
    exit(1)

pipeline = joblib.load(MODEL_PATH)
print("✅ Spam classifier loaded successfully!\n")

# ─── CLASSIFY FUNCTION ────────────────────────────────────────────────────────

def classify(text: str) -> dict:
    """Return label, confidence, and probability for a message."""
    probs = pipeline.predict_proba([text])[0]
    pred  = pipeline.predict([text])[0]
    label = "🔴 SPAM" if pred == 1 else "🟢 HAM (Not Spam)"
    return {
        "label"      : label,
        "prediction" : int(pred),
        "ham_prob"   : round(probs[0] * 100, 2),
        "spam_prob"  : round(probs[1] * 100, 2),
    }

def display_result(text: str, result: dict):
    print("\n" + "─" * 55)
    print(f"  Message   : {text[:80]}{'...' if len(text) > 80 else ''}")
    print(f"  Result    : {result['label']}")
    print(f"  Ham  Prob : {result['ham_prob']}%")
    print(f"  Spam Prob : {result['spam_prob']}%")
    print("─" * 55)

# ─── SAMPLE MESSAGES ─────────────────────────────────────────────────────────

SAMPLES = [
    "WINNER!! You have been selected for a cash prize of £1000. Call now to claim.",
    "Hey, are you free for lunch today? Let me know!",
    "Urgent! Your bank account has been compromised. Click here to verify.",
    "Can you pick up some milk on the way home please?",
    "Congratulations! You've won a FREE iPhone 15. Click this link NOW!",
    "Meeting is rescheduled to 3pm. See you there.",
    "SEXXY SINGLES in your area! Text STOP to opt out.",
    "Thanks for the birthday wishes, really appreciate it :)",
]

# ─── ARGUMENT PARSER ──────────────────────────────────────────────────────────

parser = argparse.ArgumentParser(description="Spam Email Classifier")
parser.add_argument("--text", type=str, default=None,
                    help="Message text to classify")
args = parser.parse_args()

if args.text:
    result = classify(args.text)
    display_result(args.text, result)

else:
    print("="*55)
    print("       SPAM EMAIL CLASSIFIER — DEMO MODE")
    print("="*55)
    print("\n📋 Classifying sample messages...\n")

    for msg in SAMPLES:
        result = classify(msg)
        display_result(msg, result)

    print("\n" + "="*55)
    print("         INTERACTIVE MODE — Type your own!")
    print("         (type 'exit' to quit)")
    print("="*55 + "\n")

    while True:
        user_input = input("Enter a message: ").strip()
        if user_input.lower() in ('exit', 'quit', 'q'):
            print("👋 Goodbye!")
            break
        if user_input:
            result = classify(user_input)
            display_result(user_input, result)