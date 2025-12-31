from food_model import FoodClassifier
import os
from io import BytesIO

def test_images():
    print("Initializing FoodClassifier...")
    try:
        classifier = FoodClassifier()
    except Exception as e:
        print(f"Failed to initialize classifier: {e}")
        return

    # Path to artifacts
    artifact_path = r"C:\Users\DELL\.gemini\antigravity\brain\ce0aa6e9-ea33-4b32-9932-3d11d2dda61f"
    
    # List of images to test
    images = [
        "uploaded_image_0_1767170321999.png",
        "uploaded_image_1_1767170321999.png", 
        "uploaded_image_2_1767170321999.png"
    ]

    print("\nStarting Predictions...\n")

    for img_name in images:
        full_path = os.path.join(artifact_path, img_name)
        if not os.path.exists(full_path):
            print(f"Image not found: {full_path}")
            continue
            
        print(f"Testing {img_name}...")
        try:
            with open(full_path, "rb") as f:
                content = f.read()
                
            # Simulate BytesIO stream as expected by predict
            stream = BytesIO(content)
            result = classifier.predict(stream)
            print(f"Result for {img_name}: {result}\n")
            
        except Exception as e:
            print(f"Error testing {img_name}: {e}")

if __name__ == "__main__":
    test_images()
