const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const previewContainer = document.getElementById('preview-container');
const imagePreview = document.getElementById('image-preview');
const analyzeBtn = document.getElementById('analyzeBtn');
const resultCard = document.getElementById('result-card');
const loader = document.getElementById('loader');
const resultContent = document.getElementById('resultContent');
const dishName = document.getElementById('dish-name');
const calorieCount = document.getElementById('calorie-count');
const confidenceVal = document.getElementById('confidence-val');

// Handle click
uploadArea.addEventListener('click', () => {
    fileInput.click();
});

// Handle Drag & Drop
uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('dragover');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('dragover');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
});

// Handle File Select
fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) handleFile(file);
});

function handleFile(file) {
    if (!file.type.startsWith('image/')) return;

    const reader = new FileReader();
    reader.onload = (e) => {
        imagePreview.src = e.target.result;
        previewContainer.classList.remove('hidden');
        analyzeBtn.classList.remove('hidden');
        resultCard.classList.add('hidden');
    };
    reader.readAsDataURL(file);
}

// Handle Analyze
analyzeBtn.addEventListener('click', async () => {
    const file = fileInput.files[0] || (imagePreview.src.startsWith('data:') ? dataURLtoFile(imagePreview.src, 'upload.jpg') : null);
    
    if (!file) return;

    // UI State
    analyzeBtn.classList.add('hidden');
    resultCard.classList.remove('hidden');
    resultContent.classList.add('hidden');
    loader.classList.remove('hidden');

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        // Update UI
        loader.classList.add('hidden');
        resultContent.classList.remove('hidden');
        analyzeBtn.classList.remove('hidden');

        if (data.error) {
            dishName.innerText = "Error";
            return;
        }

        dishName.innerText = data.dish;
        calorieCount.innerText = data.calories;
        confidenceVal.innerText = data.confidence + "%";
        
    } catch (error) {
        console.error(error);
        loader.classList.add('hidden');
    }
});

function dataURLtoFile(dataurl, filename) {
    var arr = dataurl.split(','), mime = arr[0].match(/:(.*?);/)[1],
        bstr = atob(arr[1]), n = bstr.length, u8arr = new Uint8Array(n);
    while(n--){
        u8arr[n] = bstr.charCodeAt(n);
    }
    return new File([u8arr], filename, {type:mime});
}
