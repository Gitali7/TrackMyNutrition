from food_model import FoodClassifier
import os
from io import BytesIO

def analyze_failures():
    print("Initializing FoodClassifier...")
    try:
        classifier = FoodClassifier()
    except Exception as e:
        print(f"Failed to initialize classifier: {e}")
        return

    # Path to artifacts
    artifact_path = r"C:\Users\DELL\.gemini\antigravity\brain\ce0aa6e9-ea33-4b32-9932-3d11d2dda61f"
    
    # List of new problem images
    # Image 0 looked like Hot Dog (misclassified as Pav Bhaji)
    # Image 1 looked like Fries (misclassified as Pakode)
    images = [
        "uploaded_image_0_1767171707174.png",
        "uploaded_image_1_1767171707174.png"
    ]

    print("\nStarting Analysis...\n")

    for img_name in images:
        full_path = os.path.join(artifact_path, img_name)
        if not os.path.exists(full_path):
            print(f"Image not found: {full_path}")
            continue
            
        print(f"Analyzing {img_name}...")
        try:
            with open(full_path, "rb") as f:
                content = f.read()
                
            stream = BytesIO(content)
            
            # Additional CLIP Test
            from PIL import Image
            img = Image.open(stream).convert("RGB")
            
            labels = [
                "a photo of indian food", 
                "a photo of western food", 
                "a photo of a hot dog", 
                "a photo of french fries", 
                "a photo of pav bhaji", 
                "a photo of pakora",
                "medical image"
            ]
            inputs = classifier.clip_processor(text=labels, images=img, return_tensors="pt", padding=True)
            outputs = classifier.clip_model(**inputs)
            probs = outputs.logits_per_image.softmax(dim=1)
            top_probs, top_idxs = probs.topk(3)
            
            print(f"--- CLIP Detailed Analysis ---")
            for i in range(3):
                idx = top_idxs[0][i].item()
                prob = top_probs[0][i].item()
                print(f"{labels[idx]}: {prob:.4f}")
            print(f"------------------------------")
            
            # Reset stream for predict
            stream.seek(0)
            result = classifier.predict(stream)
            print(f"Final Result: {result}\n")
            
        except Exception as e:
            print(f"Error testing {img_name}: {e}")

if __name__ == "__main__":
    analyze_failures()
