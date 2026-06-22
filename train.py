import os
import torch
from datasets import load_dataset
from transformers import ViTImageProcessor, ViTForImageClassification, TrainingArguments, Trainer
import evaluate
import numpy as np

# 1. Generate a synthetic dataset since the public RVL-CDIP dataset is currently offline
print("Generating a synthetic dataset for demonstration since RVL-CDIP is offline...")
from PIL import Image, ImageDraw
import random
from datasets import Dataset

labels = ["invoice", "resume", "letter", "form"]
id2label = {str(i): label for i, label in enumerate(labels)}
label2id = {label: str(i) for i, label in enumerate(labels)}

items = []
for i in range(120):
    label_idx = random.randint(0, len(labels)-1)
    # Create a dummy image representing a document
    img = Image.new("RGB", (224, 224), color=(255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((50, 100), f"DUMMY {labels[label_idx].upper()}", fill=(0, 0, 0))
    items.append({"image": img, "label": label_idx})

demo_dataset = Dataset.from_list(items)

# Split into train and validation
dataset = demo_dataset.train_test_split(test_size=20)
train_ds = dataset['train']
val_ds = dataset['test']

print(f"Demo Train size: {len(train_ds)}, Demo Validation size: {len(val_ds)}")

# 2. Load the Image Processor
model_name = "google/vit-base-patch16-224"
processor = ViTImageProcessor.from_pretrained(model_name)

def transform(example_batch):
    # Take a list of PIL images and turn them to pixel values
    # RVL-CDIP images are grayscale, ViT expects RGB, but the processor handles it if we convert
    inputs = processor([x.convert("RGB") for x in example_batch['image']], return_tensors='pt')
    inputs['label'] = example_batch['label']
    return inputs

# Apply transforms on the fly
train_ds.set_transform(transform)
val_ds.set_transform(transform)

def collate_fn(batch):
    return {
        'pixel_values': torch.stack([x['pixel_values'] for x in batch]),
        'labels': torch.tensor([x['label'] for x in batch])
    }

# 3. Load the Model
print("Loading model...")
model = ViTForImageClassification.from_pretrained(
    model_name,
    num_labels=len(labels),
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True # Important when fine-tuning a model on a new number of classes
)

# 4. Metrics
accuracy = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return accuracy.compute(predictions=predictions, references=labels)

# 5. Define Training Arguments
training_args = TrainingArguments(
    output_dir="./vit-document-classifier",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    eval_strategy="epoch",
    save_strategy="epoch",
    num_train_epochs=1, # Just 1 epoch for quick demonstration
    fp16=torch.cuda.is_available(), # Use mixed precision if GPU is available
    logging_steps=5,
    learning_rate=2e-5,
    save_total_limit=1,
    remove_unused_columns=False,
    push_to_hub=False,
    report_to="none" # Disable wandb/tensorboard for simple run
)

# 6. Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=collate_fn,
    compute_metrics=compute_metrics,
    train_dataset=train_ds,
    eval_dataset=val_ds,
)

# 7. Train!
print("Starting training...")
trainer.train()

# 8. Evaluate on validation set
print("Evaluating...")
trainer.evaluate()

# 9. Save final model
print("Saving model to ./saved_model")
trainer.save_model("./saved_model")
processor.save_pretrained("./saved_model")
print("Training complete! Model saved to ./saved_model")
