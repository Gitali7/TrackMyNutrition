import uvicorn
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
import shutil
import os
from food_model import FoodClassifier

app = FastAPI()

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Templates
templates = Jinja2Templates(directory="templates")

# Initialize Model
# We do this at startup
classifier = FoodClassifier()

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    if not file:
        return JSONResponse({"error": "No file uploaded"}, status_code=400)
    
    # Save temp file or process directly
    # FoodClassifier.predict takes bytes, but let's read it
    contents = await file.read()
    
    # Run prediction
    # We create a temporary file-like object or pass bytes if the model supports it
    # My model implementation used Image.open(image_bytes), but Image.open needs a file-like object
    # So let's wrap contents in BytesIO
    from io import BytesIO
    image_stream = BytesIO(contents)
    
    result = classifier.predict(image_stream)
    
    return JSONResponse(result)

if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
