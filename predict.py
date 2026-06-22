import sys
import torch
from transformers import ViTImageProcessor, ViTForImageClassification
from PIL import Image
import os

def predict(image_path, model_dir="./saved_model"):
    # Load the processor and model
    try:
        processor = ViTImageProcessor.from_pretrained(model_dir)
        model = ViTForImageClassification.from_pretrained(model_dir)
    except Exception as e:
        print(f"Could not load model from {model_dir}. Have you run train.py yet? Error: {e}")
        sys.exit(1)

    # Load and process image
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"Error opening image {image_path}: {e}")
        sys.exit(1)

    inputs = processor(images=image, return_tensors="pt")

    # Predict
    model.eval()
    with torch.no_grad():
        outputs = model(**inputs)
    
    logits = outputs.logits
    predicted_class_idx = logits.argmax(-1).item()
    predicted_label = model.config.id2label[predicted_class_idx]
    confidence = torch.nn.functional.softmax(logits, dim=-1)[0][predicted_class_idx].item()

    print(f"\nImage: {os.path.basename(image_path)}")
    print(f"Predicted Document Type: {predicted_label.upper()}")
    print(f"Confidence: {confidence:.2%}\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_image>")
        sys.exit(1)
    predict(sys.argv[1])
