from transformers import pipeline
from datasets import load_dataset
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

print("Loading model...")
classifier = pipeline(
    "sentiment-analysis",
    model="./model/bert-sentiment",
    tokenizer="./model/bert-sentiment"
)

print("Loading test data...")
dataset = load_dataset("imdb")
test_data = dataset["test"].shuffle(seed=42).select(range(200))

print("Running predictions...")
texts  = [t[:512] for t in test_data["text"]]
labels = test_data["label"]

results = classifier(texts, batch_size=16, truncation=True)
preds   = [1 if r["label"] == "POSITIVE" else 0 for r in results]

print("\n" + "="*50)
print("CLASSIFICATION REPORT")
print("="*50)
print(classification_report(labels, preds,
      target_names=["Negative","Positive"]))

cm = confusion_matrix(labels, preds)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Negative","Positive"],
            yticklabels=["Negative","Positive"])
plt.title("Confusion Matrix — BERT Sentiment Model")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("\nConfusion matrix saved as confusion_matrix.png")
print("Use this image in your LinkedIn post!")