from flask import Blueprint, render_template, request, jsonify
from ml.predict import predict_text
from database import get_db
from database.models import Prediction

prediction_bp = Blueprint('prediction', __name__)

@prediction_bp.route('/analyzer')
def analyzer():
    return render_template('analyzer.html')

@prediction_bp.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({"error": "Missing 'text' in request body."}), 400
    try:
        result = predict_text(data['text'])
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    # Store prediction in DB
    with get_db() as db:
        pred = Prediction(
            text=data['text'],
            prediction=result['prediction'],
            real_probability=result['real_probability'],
            fake_probability=result['fake_probability'],
            confidence=result['confidence'],
            model_name=result['model_name'],
            model_version=result['model_version']
        )
        db.add(pred)
        db.commit()
        db.refresh(pred)
    return jsonify({
        "prediction": result['prediction'],
        "real_probability": result['real_probability'],
        "fake_probability": result['fake_probability'],
        "confidence": result['confidence'],
        "model_name": result['model_name'],
        "model_version": result['model_version'],
        "timestamp": pred.timestamp.isoformat()
    })
