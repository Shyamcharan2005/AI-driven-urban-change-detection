"""
Flask web application for AI-Driven Urban Change Detection
Optimized for CPU processing

"""

import os
import time
import io
import base64
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file, redirect, url_for
from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np
import torch
import cv2
import webbrowser
import threading
from io import BytesIO
import secrets

from config import *
from model import ChangeDetectionModel
from data_loader import load_image_pair

# Initialize Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE
app.secret_key = SECRET_KEY

# Global model instance
model = None

# In-memory result cache (avoids writing files and avoids browser storage quota issues)
_RESULT_CACHE = {}  # result_id -> {"ts": float, "data": dict}
_RESULT_CACHE_TTL_SECONDS = 10 * 60  # 10 minutes

# Expose config flags to templates
app.jinja_env.globals['DEMO_MODE'] = 'DEMO_MODE' in globals() and DEMO_MODE
app.jinja_env.globals['MODEL_PRESENT'] = os.path.exists(MODEL_PATH)


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def _pil_from_uploaded_file(file_storage):
    """Read an uploaded file (werkzeug FileStorage) into a PIL Image without touching disk."""
    try:
        file_storage.stream.seek(0)
    except Exception:
        pass
    return Image.open(file_storage.stream).convert('RGB')


def _preprocess_pair_for_model(image_a_pil: Image.Image, image_b_pil: Image.Image):
    """
    Preprocess two PIL images into the tensors expected by ChangeDetectionModel.predict.
    Returns:
        (image_a_tensor, image_b_tensor) each shape: (1, 3, 512, 512)
    """
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    a_np = np.array(image_a_pil)
    b_np = np.array(image_b_pil)

    transform = A.Compose([
        A.Resize(512, 512),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

    a_tensor = transform(image=a_np)['image'].unsqueeze(0)
    b_tensor = transform(image=b_np)['image'].unsqueeze(0)
    return a_tensor, b_tensor


def _predict_from_pil_images(image_a: Image.Image, image_b: Image.Image):
    """Run prediction + visualization end-to-end without writing any files/folders."""
    start_time = time.time()

    # Load model if available (may be None in demo mode)
    model_instance = load_model_if_available()

    if model_instance is None and ('DEMO_MODE' in globals() and DEMO_MODE):
        # DEMO: simple absolute difference thresholding to simulate a mask
        a_np = np.array(image_a)
        b_np = np.array(image_b)
        # Resize to min common size if needed
        if a_np.shape != b_np.shape:
            h = min(a_np.shape[0], b_np.shape[0])
            w = min(a_np.shape[1], b_np.shape[1])
            a_np = cv2.resize(a_np, (w, h), interpolation=cv2.INTER_AREA)
            b_np = cv2.resize(b_np, (w, h), interpolation=cv2.INTER_AREA)

        diff = cv2.absdiff(a_np, b_np)
        gray = cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)
        th = DEMO_THRESHOLD if 'DEMO_THRESHOLD' in globals() else 30
        _, mask_bin = cv2.threshold(gray, th, 1, cv2.THRESH_BINARY)
        mask = mask_bin.astype(np.uint8)
        # Confidence map as normalized gray difference (0..1)
        confidence_map = (gray / 255.0).astype(np.float32)
        demo_mode = True
    else:
        # Real model inference path (in-memory preprocessing)
        image_a_tensor, image_b_tensor = _preprocess_pair_for_model(image_a, image_b)
        prediction, confidence = model_instance.predict(image_a_tensor, image_b_tensor)
        mask = prediction[0].numpy()
        confidence_map = confidence[0].numpy()
        demo_mode = False

    # Calculate statistics
    stats = calculate_change_statistics(mask, confidence_map)

    # Create visualization
    visualization, overlay, result = create_visualization(image_a, image_b, mask, confidence_map)

    processing_time = time.time() - start_time

    # Return visualization as base64 (no filesystem writes)
    visualization_b64 = image_to_base64(visualization)

    return {
        'success': True,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        **stats,
        'visualization': visualization_b64,
        'processing_time': round(processing_time, 2),
        'demo_mode': demo_mode
    }


def _purge_result_cache(now_ts: float | None = None):
    """Remove expired cached results."""
    if now_ts is None:
        now_ts = time.time()
    expired = [k for k, v in _RESULT_CACHE.items() if (now_ts - v.get("ts", 0)) > _RESULT_CACHE_TTL_SECONDS]
    for k in expired:
        _RESULT_CACHE.pop(k, None)


def _store_result_in_cache(result_data: dict) -> str:
    """Store result payload in memory and return a short id."""
    _purge_result_cache()
    result_id = secrets.token_urlsafe(16)
    _RESULT_CACHE[result_id] = {"ts": time.time(), "data": result_data}
    return result_id


def load_model_if_available():
    """Load the trained model if available"""
    global model
    if model is None:
        if os.path.exists(MODEL_PATH):
            print(f"Loading model from {MODEL_PATH}...")
            model = ChangeDetectionModel(model_path=MODEL_PATH, device=DEVICE)
            print("Model loaded successfully!")
        else:
            print(f"Model not found at {MODEL_PATH}")
            print("Please train the model first using: python train.py")
    return model


def create_visualization(before_img, after_img, mask, confidence_map):
    """Create a visualization of the change detection results"""
    # Convert images to numpy arrays
    if isinstance(before_img, Image.Image):
        before_img = np.array(before_img)
    if isinstance(after_img, Image.Image):
        after_img = np.array(after_img)
    
    # Resize mask to match image size
    mask = cv2.resize(mask.astype(np.uint8), (before_img.shape[1], before_img.shape[0]), 
                     interpolation=cv2.INTER_NEAREST)
    
    # Create overlay
    overlay = before_img.copy()
    overlay[mask == 1] = [255, 0, 0]  # Red overlay for changes
    result = cv2.addWeighted(overlay, 0.5, before_img, 0.5, 0)
    
    # Create side-by-side comparison
    comparison = np.hstack([before_img, after_img, result])
    
    return comparison, overlay, result


def calculate_change_statistics(mask, confidence_map):
    """Calculate change detection statistics"""
    total_pixels = mask.size
    change_pixels = np.sum(mask == 1)
    change_ratio = change_pixels / total_pixels
    
    # Calculate average confidence for changed pixels
    avg_confidence = np.mean(confidence_map[mask == 1]) if change_pixels > 0 else 0.0
    
    # Determine change type
    if change_ratio > 0.1:
        change_type = "Major changes detected"
        model_confidence = "High"
    elif change_ratio > 0.05:
        change_type = "Moderate changes detected"
        model_confidence = "Medium"
    elif change_ratio > 0.01:
        change_type = "Minor changes detected"
        model_confidence = "Medium"
    else:
        change_type = "Minimal or no changes detected"
        model_confidence = "Low"
    
    return {
        'change_type': change_type,
        'change_ratio': round(change_ratio * 100, 2),
        'change_pixels': int(change_pixels),
        'total_pixels': int(total_pixels),
        'average_confidence': round(float(avg_confidence), 2),
        'model_confidence': model_confidence
    }


def image_to_base64(image_array):
    """Convert image array to base64 string"""
    if isinstance(image_array, np.ndarray):
        if image_array.dtype != np.uint8:
            image_array = (image_array * 255).astype(np.uint8)
        pil_image = Image.fromarray(image_array)
    else:
        pil_image = image_array
    
    buffered = io.BytesIO()
    pil_image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/png;base64,{img_str}"


@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')


@app.route('/upload')
def upload_page():
    """Upload page"""
    return render_template('upload.html')


@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')


@app.route('/upload_files', methods=['POST'])
def upload_files():
    """Legacy endpoint (kept for compatibility) - does NOT write files to disk."""
    try:
        return jsonify({
            'success': False,
            'error': 'This endpoint is deprecated. Please use POST /api/predict instead.'
        }), 410
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for change detection prediction"""
    try:
        if 'image_a' not in request.files or 'image_b' not in request.files:
            return jsonify({'error': 'Please upload both images'}), 400

        file_a = request.files['image_a']
        file_b = request.files['image_b']

        if file_a.filename == '' or file_b.filename == '':
            return jsonify({'error': 'No files selected'}), 400

        if not (allowed_file(file_a.filename) and allowed_file(file_b.filename)):
            return jsonify({'error': 'Invalid file format. Please use PNG, JPG, or JPEG'}), 400

        image_a = _pil_from_uploaded_file(file_a)
        image_b = _pil_from_uploaded_file(file_b)

        full_result = _predict_from_pil_images(image_a, image_b)
        result_id = _store_result_in_cache(full_result)

        # Return a small payload (avoid browser storage quota). Client can fetch full data by id.
        small_result = dict(full_result)
        small_result.pop('visualization', None)
        small_result['result_id'] = result_id
        return jsonify(small_result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/result/<result_id>', methods=['GET'])
def api_result(result_id):
    """Fetch a previously computed result (in-memory cache)."""
    _purge_result_cache()
    item = _RESULT_CACHE.get(result_id)
    if not item:
        return jsonify({'success': False, 'error': 'Result not found or expired. Please run detection again.'}), 404
    return jsonify(item["data"])


@app.route('/process')
def process():
    """Process page - shows results"""
    file_a = request.args.get('file_a')
    file_b = request.args.get('file_b')
    
    if not file_a or not file_b:
        return redirect(url_for('upload_page'))
    
    return render_template('result.html', file_a=file_a, file_b=file_b)

@app.route('/results')
def results():
    """Results page - displays detection results"""
    return render_template('result.html')


@app.route('/download_report', methods=['POST'])
def download_report():
    """Generate and download an HTML report from detection results"""
    try:
        data = request.get_json(force=True)
        if not data or not data.get('success'):
            return jsonify({'error': 'No detection data provided'}), 400

        timestamp = data.get('timestamp') or datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        change_type = data.get('change_type', 'N/A')
        change_ratio = data.get('change_ratio', 0)
        change_pixels = data.get('change_pixels', 0)
        total_pixels = data.get('total_pixels', 0)
        avg_conf = data.get('average_confidence', 0)
        model_conf = data.get('model_confidence', 'N/A')
        processing_time = data.get('processing_time', 0)
        visualization_url = data.get('visualization_url')
        visualization_base64 = data.get('visualization')  # Base64 visualization (preferred)
        demo_mode = data.get('demo_mode', False)

        # Get image as base64 for embedding in standalone HTML
        img_base64 = None
        if visualization_base64:
            # Already in base64 format
            img_base64 = visualization_base64
        elif visualization_url:
            # Load image from URL and convert to base64
            try:
                # Remove leading slash if present
                img_path = visualization_url.lstrip('/')
                if os.path.exists(img_path):
                    with open(img_path, 'rb') as img_file:
                        img_data = img_file.read()
                        img_base64 = base64.b64encode(img_data).decode('utf-8')
                        img_base64 = f"data:image/png;base64,{img_base64}"
            except Exception as e:
                print(f"Warning: Could not load image for report: {e}")

        # Build image HTML
        img_html = ''
        if img_base64:
            demo_badge = '<div class="badge badge-amber" style="margin-bottom:8px">Demo Mode Visualization</div>' if demo_mode else ''
            img_html = f'''
  {demo_badge}
  <img src="{img_base64}" alt="Visualization" style="max-width:100%;height:auto;border:1px solid #e5e7eb;border-radius:8px">
'''
        else:
            img_html = '<div class="badge badge-amber" style="margin-bottom:8px">No image available</div>'

        html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AI Urban Change Detection Report</title>
<style>
body{{font-family:Arial,Helvetica,sans-serif;margin:24px;color:#222}}
.header{{display:flex;justify-content:space-between;align-items:center;margin-bottom:16px}}
.title{{font-size:22px;font-weight:700}}
.meta{{color:#666}}
.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:16px 0}}
.card{{border:1px solid #e5e7eb;border-radius:8px;padding:12px;background:#fafafa}}
.label{{font-size:12px;color:#6b7280;text-transform:uppercase;letter-spacing:.04em}}
.value{{font-size:16px;font-weight:600;margin-top:4px}}
.image{{text-align:center;margin-top:16px}}
.badge{{display:inline-block;padding:4px 8px;border-radius:999px;font-size:12px}}
.badge-green{{background:#dcfce7;color:#166534}}
.badge-amber{{background:#fef3c7;color:#92400e}}
.footer{{margin-top:24px;font-size:12px;color:#6b7280}}
table{{border-collapse:collapse;width:100%}}
th,td{{border:1px solid #e5e7eb;padding:8px;text-align:left}}
</style>
</head>
<body>
<div class="header">
  <div class="title">AI-Driven Urban Change Detection - Report</div>
  <div class="meta">Generated: {timestamp}</div>
</div>
<div class="grid">
  <div class="card"><div class="label">Change Type</div><div class="value">{change_type}</div></div>
  <div class="card"><div class="label">Change Ratio</div><div class="value">{change_ratio}%</div></div>
  <div class="card"><div class="label">Model Confidence</div><div class="value">{model_conf}</div></div>
  <div class="card"><div class="label">Change Pixels</div><div class="value">{change_pixels}</div></div>
  <div class="card"><div class="label">Total Pixels</div><div class="value">{total_pixels}</div></div>
  <div class="card"><div class="label">Avg. Confidence</div><div class="value">{avg_conf}</div></div>
</div>
<div class="card">
  <div class="label">Processing Time</div>
  <div class="value">{processing_time} s</div>
</div>
<div class="image">
  <h3>Visualization (Before | After | Result)</h3>
{img_html}
</div>
<div class="footer">
  <p>This report summarizes automated change detection over an image pair using a UNet-ResNet50 model.</p>
  <p>Includes: change ratio, confidence metrics, and a combined visualization.</p>
</div>
</body>
</html>
"""

        buffer = BytesIO(html.encode('utf-8'))
        filename = f"change_detection_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        return send_file(buffer, mimetype='text/html', as_attachment=True, download_name=filename)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("=" * 70)
    print("AI-Driven Urban Change Detection - Web Application")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Flask Host: {FLASK_HOST}")
    print(f"Flask Port: {FLASK_PORT}")
    print("=" * 70)
    
    # Try to load model
    load_model_if_available()

    # Open default web browser shortly after server starts
    # Only open in the main process, not the reloader subprocess
    def _open_browser():
        time.sleep(1.5)  # Wait for server to fully start
        url = f"http://{FLASK_HOST}:{FLASK_PORT}"
        print(f"\n[INFO] Opening browser to: {url}")
        try:
            webbrowser.open(url)
        except Exception as e:
            print(f"[WARNING] Could not open browser automatically: {e}")
            print(f"Please manually open: {url}")

    # Only open browser in main process (not in Flask reloader subprocess)
    # WERKZEUG_RUN_MAIN is set to 'true' only in the main process
    if os.environ.get('WERKZEUG_RUN_MAIN') != 'true':
        # This is the main process, open browser
        browser_thread = threading.Thread(target=_open_browser, daemon=True)
        browser_thread.start()

    # Run Flask app
    app.run(
        host=FLASK_HOST,
        port=FLASK_PORT,
        debug=FLASK_DEBUG,
        use_reloader=True  # Explicitly enable reloader
    )

