from transformers import pipeline, CLIPProcessor, CLIPModel
from PIL import Image
import json
import logging
import torch

# Suppress warnings
logging.getLogger("transformers").setLevel(logging.ERROR)

class FoodClassifier:
    def __init__(self):
        print("Loading Models (this may take a few moments)...")
        
        # 1. CLIP for Food vs Non-Food filtering
        print("- Loading CLIP model...")
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        
        # 2. Indian Food Model
        print("- Loading Indian Food model...")
        self.indian_classifier = pipeline("image-classification", model="DrishtiSharma/finetuned-ViT-Indian-Food-Classification-v3")
        
        # 3. General/Western Food Model
        print("- Loading General Food-101 model...")
        self.general_classifier = pipeline("image-classification", model="nateraw/food")
        
        # Load Calorie Data
        print("- Loading Calorie database...")
        try:
            with open("calories.json", "r") as f:
                self.calorie_db = json.load(f)
        except FileNotFoundError:
            self.calorie_db = {}
            print("Warning: calories.json not found.")
            
        print("All models loaded successfully!")

    def is_food(self, image):
        """
        Uses CLIP to determine if the image is food, an x-ray, or a general object.
        """
        labels = ["a photo of food", "a delicious meal", "an x-ray image", "a medical scan", "a random object", "a person"]
        inputs = self.clip_processor(text=labels, images=image, return_tensors="pt", padding=True)
        
        outputs = self.clip_model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1)
        
        # Get top prediction
        top_prob, top_idx = probs.topk(1)
        predicted_label = labels[top_idx.item()]
        confidence = top_prob.item()
        
        print(f"CLIP Classification: '{predicted_label}' with confidence {confidence:.2f}")
        
        if "x-ray" in predicted_label or "medical" in predicted_label:
            valid_food=False
            msg = "Not Food (Medical Image Detected)"
        elif "food" in predicted_label or "meal" in predicted_label:
            valid_food=True
            msg="Food"
        else:
            # If uncertain but confidence is low, might still try? 
            # But let's be strict for "random object"
            if confidence > 0.6:
                valid_food=False
                msg = f"Not Food ({predicted_label})"
            else:
                valid_food=True # Give benefit of doubt
                msg = "Food"

        return valid_food, msg
    
    def get_cuisine_context(self, image):
        """
        Ask CLIP specifically about cuisine types and common confusing items.
        """
        labels = [
            "indian food", 
            "western food", 
            "hot dog", 
            "fries", 
            "pizza", 
            "burger",
            "pakora"
        ]
        inputs = self.clip_processor(text=labels, images=image, return_tensors="pt", padding=True)
        outputs = self.clip_model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1)
        
        top_val, top_idx = probs.topk(1)
        return labels[top_idx.item()], top_val.item()

    def predict(self, image_stream):
        try:
            img = Image.open(image_stream).convert('RGB')
            
            # Step 1: Check if it's food
            is_food_flag, message = self.is_food(img)
            if not is_food_flag:
                return {"error": message, "dish": "N/A", "calories": 0, "confidence": 0}
            
            # Step 2: Get Context from CLIP
            clip_label, clip_conf = self.get_cuisine_context(img)
            print(f"CLIP Context: '{clip_label}' ({clip_conf:.2f})")

            # Step 3: Run both classifiers
            indian_results = self.indian_classifier(img)
            general_results = self.general_classifier(img)
            
            top_indian = indian_results[0]
            top_general = general_results[0]
            
            print(f"Indian Model: {top_indian['label']} ({top_indian['score']:.2f})")
            print(f"General Model: {top_general['label']} ({top_general['score']:.2f})")
            
            # Step 4: Strict Ensemble Logic
            
            raw_indian = top_indian['score']
            raw_general = top_general['score']
            
            final_result = None

            # Priority 1: High Confidence General Model (e.g. Fries 0.98)
            # Food-101 is generally very accurate for its classes.
            if raw_general > 0.95:
                # Check for rare Indian collision (e.g. general thinks it's pizza, but it uses Indian toppings?)
                # Only override if Indian is ALSO extremely confident and CLIP supports it.
                if raw_indian > 0.99 and clip_label in ["indian food", "pakora", "samosa", "biryani"]:
                     final_result = top_indian
                else:
                     final_result = top_general
            
            # Priority 2: CLIP Specific Override (e.g. Hot Dog)
            elif clip_label in ["hot dog", "fries", "burger", "pizza"] and clip_conf > 0.8:
                 # If visual models failed (low confidence), trust CLIP
                 # Or if CLIP is very confident, just output it.
                 # We construct a fake result dict
                 final_result = {"label": clip_label, "score": clip_conf}
                 print(f"Override: Using CLIP label '{clip_label}' ({clip_conf:.2f})")

            # Priority 3: Indian Model Boosted
            # If we are here, General model is < 0.95
            else:
                 indian_score = raw_indian
                 general_score = raw_general
                 
                 # Boost Indian if CLIP agrees (domain match)
                 if clip_label in ["indian food", "pakora", "samosa", "biryani", "dosa", "chapati"]:
                      # Only boost if the Indian model predicts an Indian dish (not 'pizza')
                      # We can assume Indian model classes are Indian, EXCEPT pizza/burger etc?
                      if top_indian['label'] not in ["pizza", "hamburger", "fried_rice"]:
                           indian_score += 0.3
                           
                 # Boost General if CLIP agrees
                 if clip_label in ["western food", "hot dog", "fries", "burger", "pizza"]:
                      general_score += 0.3

                 print(f"Adjusted Scores -> Indian: {indian_score:.2f}, General: {general_score:.2f}")

                 if indian_score > general_score:
                     final_result = top_indian
                 else:
                     final_result = top_general

            final_label = final_result['label']
            final_conf = final_result['score']

            # Get Calories
            label_key = final_label.lower().replace(" ", "_")
            calories = self.calorie_db.get(label_key, "Unknown")
            
            # Fuzzy match
            if calories == "Unknown":
                for key in self.calorie_db:
                    if key in label_key or label_key in key:
                        calories = self.calorie_db[key]
                        break
            
            # Fallback split
            if calories == "Unknown":
                 parts = label_key.split('_')
                 for part in parts:
                     for key in self.calorie_db:
                         if part in key:
                             calories = self.calorie_db[key]
                             break
                     if calories != "Unknown": break

            return {
                "dish": final_label.replace("_", " ").title(),
                "calories": calories,
                "confidence": round(final_conf * 100, 2)
            }
            
        except Exception as e:
            print(f"Error during prediction: {e}")
            return {"error": str(e)}
