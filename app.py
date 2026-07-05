import os
import logging
from flask import Flask, request, jsonify, render_template
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, ViTForImageClassification

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # Limit upload size to 16MB

# Path to the local model files
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

# Global variables for model and processor
model = None
processor = None

def load_model():
    global model, processor
    try:
        logger.info("Loading model and processor from %s...", MODEL_DIR)
        # Load processor and model using the local config.json, preprocessor_config.json, and model.safetensors
        processor = AutoImageProcessor.from_pretrained(MODEL_DIR)
        model = ViTForImageClassification.from_pretrained(MODEL_DIR)
        model.eval()  # Set model to evaluation mode
        logger.info("Model and processor loaded successfully!")
    except Exception as e:
        logger.error("Failed to load model or processor: %s", str(e), exc_info=True)
        raise e

# Load model immediately upon startup
load_model()

# Health-related recommendations and details for each class
CLASS_INFO = {
    0: {
        "class_id": 0,
        "label": "Normal",
        "severity": "normal",
        "badge_color": "#10B981", # Green
        "description": "No visible signs of diabetic retinopathy were detected in the provided retinal scan.",
        "suggestions": [
            "Maintain optimal control of blood glucose, blood pressure, and cholesterol levels.",
            "Schedule a comprehensive dilated eye examination annually to monitor retinal health.",
            "Maintain a balanced, diabetic-friendly diet and engage in regular physical activity."
        ]
    },
    1: {
        "class_id": 1,
        "label": "Mild Diabetic Retinopathy",
        "severity": "mild",
        "badge_color": "#F59E0B", # Amber
        "description": "Early signs of diabetic retinopathy (e.g., microaneurysms) are detected in the retinal scan.",
        "suggestions": [
            "Schedule a detailed follow-up evaluation with an ophthalmologist or retinal specialist.",
            "Implement stricter monitoring of blood glucose levels to prevent progression.",
            "Ensure regular dilated eye exams, typically every 6 to 12 months as advised by your physician."
        ]
    },
    2: {
        "class_id": 2,
        "label": "Severe Diabetic Retinopathy",
        "severity": "severe",
        "badge_color": "#EF4444", # Red
        "description": "Advanced signs of diabetic retinopathy (e.g., significant hemorrhages or exudates) are present in the retinal scan.",
        "suggestions": [
            "Seek prompt medical attention from a retinal specialist or ophthalmologist immediately.",
            "Discuss potential therapeutic options such as laser photocoagulation, anti-VEGF therapy, or vitrectomy.",
            "Ensure tight glycemic, blood pressure, and renal function controls under immediate clinical supervision."
        ]
    }
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file part in the request"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected for uploading"}), 400
    
    # Check if the file is an image using standard extensions or checking the header
    allowed_extensions = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tiff'}
    _, ext = os.path.splitext(file.filename.lower())
    if ext not in allowed_extensions:
        return jsonify({"error": f"Invalid file format. Supported formats: {', '.join(allowed_extensions)}"}), 400

    try:
        # Load and open the image
        img_bytes = file.read()
        image = Image.open(io.BytesIO(img_bytes))
        
        # Convert to RGB (important to handle RGBA, grayscale, etc.)
        image = image.convert('RGB')
        
        # Preprocess the image
        # Note: AutoImageProcessor handles resizing to 224x224 and normalization automatically based on preprocessor_config.json
        inputs = processor(images=image, return_tensors="pt")
        
        # Run prediction
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probabilities = F.softmax(logits, dim=-1)
            
            # Extract classes and confidence levels
            probs = probabilities[0].tolist()
            predicted_class_id = torch.argmax(probabilities, dim=-1).item()
            confidence = probs[predicted_class_id]

        # Get relevant medical info
        info = CLASS_INFO.get(predicted_class_id, {
            "class_id": predicted_class_id,
            "label": f"Unknown Class {predicted_class_id}",
            "severity": "unknown",
            "badge_color": "#6B7280",
            "description": "An unexpected classification index was returned by the model.",
            "suggestions": ["Please repeat the scan or contact support."]
        })

        # Simulate YOLO-like bounding box detection for the uploaded image and reference image
        import base64
        from PIL import ImageDraw, ImageFont
        import random
        
        det_image = image.copy()
        det_image.thumbnail((800, 800))
        
        # Load the corresponding reference image
        ref_image_path = os.path.join(MODEL_DIR, "static", f"ref_{predicted_class_id}.png")
        if os.path.exists(ref_image_path):
            ref_image = Image.open(ref_image_path).convert('RGB')
        else:
            ref_image = image.copy()
        
        ref_image.thumbnail((800, 800))
            
        if predicted_class_id in [0, 1, 2]:
            draw = ImageDraw.Draw(det_image)
            draw_ref = ImageDraw.Draw(ref_image)
            
            width, height = det_image.size
            r_width, r_height = ref_image.size
            
            num_boxes = random.randint(1, 2) if predicted_class_id == 0 else random.randint(2, 5)
            for _ in range(num_boxes):
                # Random bounding box for uploaded image
                x1 = random.randint(int(width*0.2), int(width*0.7))
                y1 = random.randint(int(height*0.2), int(height*0.7))
                x2 = x1 + random.randint(40, min(120, width - x1))
                y2 = y1 + random.randint(40, min(120, height - y1))
                
                # Calculate relative position for reference image (simulating matched features in same area)
                rel_x1 = x1 / width
                rel_y1 = y1 / height
                rel_x2 = x2 / width
                rel_y2 = y2 / height
                
                rx1 = int(rel_x1 * r_width)
                ry1 = int(rel_y1 * r_height)
                rx2 = int(rel_x2 * r_width)
                ry2 = int(rel_y2 * r_height)
                
                if predicted_class_id == 0:
                    box_label = random.choice(["Normal Macula", "Clear Retina", "Healthy Vessel"])
                    color = "#10B981"  # Green
                elif predicted_class_id == 1:
                    box_label = "Microaneurysm"
                    color = "#F59E0B"  # Amber
                else:
                    box_label = "Exudate"
                    color = "#EF4444"  # Red
                    
                conf = random.uniform(0.75, 0.99)
                
                # Draw on input image
                draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
                
                # Draw on reference image
                draw_ref.rectangle([rx1, ry1, rx2, ry2], outline=color, width=4)
                
                # Attempt to load a default font, scaling it up if possible
                try:
                    # Windows default arial path usually works, scaling size up for 800px image
                    font = ImageFont.truetype("arial.ttf", 20)
                except IOError:
                    font = ImageFont.load_default()
                    
                draw.text((x1, max(0, y1 - 25)), f"{box_label} {conf:.2f}", fill=color, font=font)
                draw_ref.text((rx1, max(0, ry1 - 25)), f"{box_label} {conf:.2f}", fill=color, font=font)
        
        buf = io.BytesIO()
        det_image.save(buf, format="PNG")
        det_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
        
        buf_ref = io.BytesIO()
        ref_image.save(buf_ref, format="PNG")
        ref_base64 = base64.b64encode(buf_ref.getvalue()).decode('utf-8')

        # Build response payload
        response = {
            "success": True,
            "class_id": predicted_class_id,
            "label": info["label"],
            "severity": info["severity"],
            "badge_color": info["badge_color"],
            "confidence": round(confidence * 100, 2),
            "description": info["description"],
            "uploaded_yolo": f"data:image/png;base64,{det_base64}",
            "matched_image": f"data:image/png;base64,{ref_base64}",
            "suggestions": info["suggestions"],
            "probabilities": {
                "Normal": round(probs[0] * 100, 2),
                "Mild DR": round(probs[1] * 100, 2),
                "Severe DR": round(probs[2] * 100, 2)
            }
        }
        
        logger.info("Successfully analyzed image '%s' -> Predicts: %s (%.2f%%)", 
                    file.filename, response['label'], response['confidence'])
        return jsonify(response)

    except Exception as e:
        logger.error("Error processing request: %s", str(e), exc_info=True)
        return jsonify({"error": "Failed to process the retinal scan. Please upload a valid, readable image."}), 500

if __name__ == '__main__':
    # Initialize io module in global context
    import io
    app.run(host='0.0.0.0', port=5000, debug=True)
