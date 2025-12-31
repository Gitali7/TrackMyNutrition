# TrackMyNutrition 🥗

**TrackMyNutrition** is a modern AI-powered web application that helps users track their nutrition by simply uploading an image of their food. The system automatically identifies the dish from a comprehensive list of **101 global cuisines** (including Indian, Western, and Asian dishes) and provides an immediate calorie estimate.

## 🚀 Key Features

*   **Global Dish Recognition**: Detects 101 different types of food (e.g., *Pizza, Sushi, Samosa, Tacos, Butter Chicken*).
*   **Instant Calorie Estimation**: Maps identified dishes to a dedicated calorie database.
*   **Modern UI**: Beautiful, responsive, and animated frontend using HTML5, CSS3, and JavaScript.
*   **Confidence Score**: Displays how certain the AI is about its prediction.

---

## 🛠️ Techniques & Tech Stack

This project integrates state-of-the-art Deep Learning with a robust web framework:

*   **Language**: Python 3.9+
*   **Web Framework**: **FastAPI** (High-performance async web framework).
*   **AI/ML Library**: **Hugging Face Transformers** & **PyTorch**.
*   **Frontend**: Vanilla JavaScript (ES6+), CSS3 (Modern Variables & Flexbox), HTML5.
*   **Templating**: Jinja2 (for serving the initial HTML structure).

---

## 🧠 Model Architecture

We utilize a **Fine-Tuned Vision Transformer (ViT)** model specialized for food classification.

1.  **Base Model**: The underlying architecture is a Deep Learning model (likely Vision Transformer or ResNet) pre-trained on the massive **ImageNet** dataset.
2.  **Fine-Tuning**: The model has been specifically fine-tuned on the **Food-101** dataset, which consists of **101,000 images** across **101 food categories**.
3.  **Inference**:
    *   **Input**: Raw RGB Image.
    *   **Preprocessing**: Resizes to 224x224, normalizes pixel values (Mean/Std Dev).
    *   **Forward Pass**: The image passes through the Transformer layers, improved to focus on food textures and shapes.
    *   **Output**: Probability distribution over 101 classes.

---

## 🔄 Data Flow

How the application processes a single request:

1.  **User Action**: User drags & drops an image onto the web interface.
2.  **Frontend Request**: `script.js` creates a `FormData` object and sends an asynchronous **POST** request to the `/predict` API endpoint.
3.  **API Reception**: **FastAPI** (`app.py`) receives the `UploadFile` stream.
4.  **Image Processing**:
    *   The raw bytes are converted into a **PIL Image** object.
    *   The image is passed to the **Transformers Pipeline** (`food_model.py`).
5.  **Model Inference**: The AI model analyzes the image and returns the top predicted label (e.g., `hamburger`) and a confidence score (e.g., `0.98`).
6.  **Calorie Lookup**: The backend normalizes the label (e.g., `hamburger` -> `Hamburger`) and queries the `calories.json` database for nutritional info.
7.  **Response**: The server sends back a JSON response:
    ```json
    {
      "dish": "Hamburger",
      "calories": 295,
      "confidence": 98.5
    }
    ```
8.  **UI Update**: The JavaScript receives data and dynamically updates the DOM to show the result card with animations.

---

## 🏃‍♂️ How to Run This Project

Follow these steps to run the application on your local machine.

### Prerequisites
*   Python 3.8 or higher installed.

### Step 1: Install Dependencies
Open your terminal/command prompt in the project folder and run:

```bash
pip install -r requirements.txt
```
*This will install FastAPI, Uvicorn, PyTorch, Transformers, and other necessary libraries.*

### Step 2: Start the Server
Run the application using Uvicorn:

```bash
uvicorn app:app --reload
```
*You should see output indicating the server is running at `http://127.0.0.1:8000`.*

### Step 3: Use the App
1.  Open your web browser (Chrome, Edge, Firefox).
2.  Go to: **[http://localhost:8000](http://localhost:8000)**
3.  Upload an image of food (e.g., a photo of a Pizza or Apple Pie).
4.  See the Magic! ✨
