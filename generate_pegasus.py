import os
from transformers import PegasusForConditionalGeneration, PegasusTokenizer
import torch

MODEL_DIR = "pegasus_out"

# Make sure the folder exists and has files
if not os.path.isdir(MODEL_DIR) or not os.listdir(MODEL_DIR):
    print("⚠️ Could not load fine-tuned model, using base Pegasus instead.")
    MODEL_DIR = "google/pegasus-xsum"

# Load tokenizer and model
tokenizer = PegasusTokenizer.from_pretrained(MODEL_DIR)
model = PegasusForConditionalGeneration.from_pretrained(MODEL_DIR)

def generate_title(story):
    inputs = tokenizer(story, truncation=True, padding="longest", return_tensors="pt")
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_length=16,
            num_beams=5,
            early_stopping=True,
            temperature=0.8,
            top_p=0.9
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)

# Run interactive loop
while True:
    story = input("\nEnter your story context (or 'q' to quit): ").strip()
    if story.lower() == 'q':
        break
    title = generate_title(story)
    print(f"\nGenerated Title: {title}")
