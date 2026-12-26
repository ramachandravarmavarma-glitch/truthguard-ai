from flask import Blueprint, render_template, request, jsonify, flash, redirect, url_for, current_app
from flask_login import login_required
import os
from werkzeug.utils import secure_filename
from ml.dataset import load_and_clean_dataset, dataset_statistics
from database import get_db
from database.models import DatasetInfo


dataset_bp = Blueprint('dataset', __name__)

@dataset_bp.route('/dataset')
def dataset_page():
    return render_template('dataset.html')

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'csv'}

@dataset_bp.route('/api/dataset/upload', methods=['POST'])
def api_dataset_upload():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "File type not allowed"}), 400
    filename = secure_filename(file.filename)
    upload_path = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
    os.makedirs(current_app.config['UPLOAD_FOLDER'], exist_ok=True)
    file.save(upload_path)
    # Load and clean dataset to validate
    try:
        df = load_and_clean_dataset(upload_path)
    except Exception as e:
        return jsonify({"error": f"Dataset validation failed: {str(e)}"}), 400
    stats = dataset_statistics(df)
    # Save dataset info to DB
    with get_db() as db:
        ds = DatasetInfo(
            filename=filename,
            records=len(df),
            real_count=stats['real_records'],
            fake_count=stats['fake_records']
        )
        db.add(ds)
        db.commit()
    return jsonify({
        "status": "uploaded",
        "records": stats['total_records'],
        "real": stats['real_records'],
        "fake": stats['fake_records'],
        "average_word_count": stats['average_word_count']
    })
