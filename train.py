from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
import numpy as np
from evaluate import load as load_metric
import os

MODEL_NAME = "distilbert-base-uncased"
SAVE_PATH  = "./model/bert-sentiment"
os.makedirs(SAVE_PATH, exist_ok=True)

print("Step 1/4 — Loading dataset...")
dataset = load_dataset("imdb")
train_data = dataset["train"].shuffle(seed=42).select(range(200))
test_data  = dataset["test"].shuffle(seed=42).select(range(50))
print(f"  Train: {len(train_data)} samples")
print(f"  Test:  {len(test_data)} samples")

print("Step 2/4 — Tokenizing...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(batch):
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=256
    )

train_tok = train_data.map(tokenize, batched=True)
test_tok  = test_data.map(tokenize, batched=True)
train_tok.set_format("torch",
    columns=["input_ids","attention_mask","label"])
test_tok.set_format("torch",
    columns=["input_ids","attention_mask","label"])
print("  Done.")

print("Step 3/4 — Loading model...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=2
)

accuracy = load_metric("accuracy")
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return accuracy.compute(predictions=preds, references=labels)

args = TrainingArguments(
    output_dir=SAVE_PATH,
    num_train_epochs=3,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    logging_steps=100,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_tok,
    eval_dataset=test_tok,
    compute_metrics=compute_metrics,
)

print("Step 4/4 — Training... (this takes 30–60 mins on CPU)")
trainer.train()
trainer.save_model(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)
print(f"\nModel saved to {SAVE_PATH}")