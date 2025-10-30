import os
from datasets import load_dataset
from transformers import (
    PegasusForConditionalGeneration,
    PegasusTokenizer,
    Trainer,
    TrainingArguments,
)

# -----------------------------
# Load base Pegasus model
# -----------------------------
MODEL_NAME = "google/pegasus-xsum"
tokenizer = PegasusTokenizer.from_pretrained(MODEL_NAME)
model = PegasusForConditionalGeneration.from_pretrained(MODEL_NAME)

# -----------------------------
# Load dataset (example: XSum)
# -----------------------------
dataset = load_dataset("xsum")
train_data = dataset["train"].select(range(16))
val_data = dataset["validation"].select(range(4))

# -----------------------------
# Preprocess / Tokenize function
# -----------------------------
def preprocess(batch):
    inputs = batch["document"]
    model_inputs = tokenizer(
        inputs, truncation=True, padding="max_length", max_length=512
    )
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            batch["summary"], truncation=True, padding="max_length", max_length=64
        )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

train_data = train_data.map(preprocess, batched=True)
val_data = val_data.map(preprocess, batched=True)

# -----------------------------
# Training Configuration
# -----------------------------
training_args = TrainingArguments(
    output_dir="pegasus_out",
    eval_strategy="epoch",  # ✅ Updated for Transformers v4.57.1
    save_strategy="epoch",
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    num_train_epochs=1,
    logging_dir="logs",
    logging_steps=10,
)

# -----------------------------
# Trainer Initialization
# -----------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=val_data,
)

# -----------------------------
# Train and Save the Model
# -----------------------------
trainer.train()
model.save_pretrained("pegasus_out")
tokenizer.save_pretrained("pegasus_out")

print("\n✅ Training complete! Model saved to 'pegasus_out/'")
