from flask import Blueprint, render_template, request, jsonify
from flask_login import login_required
from database import get_db
from database.models import Prediction

history_bp = Blueprint('history', __name__)

@history_bp.route('/history')
def history_page():
    return render_template('history.html')

@history_bp.route('/api/history')
def api_history():
    # Parameters for pagination and filtering
    page = int(request.args.get('page', 1))
    per_page = int(request.args.get('per_page', 20))
    pred_filter = request.args.get('prediction')  # 'real' or 'fake'
    search = request.args.get('search', '').strip()

    with get_db() as db:
        query = db.query(Prediction)
        if pred_filter:
            if pred_filter.lower() == 'real':
                query = query.filter(Prediction.prediction == 0)
            elif pred_filter.lower() == 'fake':
                query = query.filter(Prediction.prediction == 1)
        if search:
            query = query.filter(Prediction.text.ilike(f"%{search}%"))
        total = query.count()
        preds = query.order_by(Prediction.timestamp.desc())\
                     .offset((page - 1) * per_page)\
                     .limit(per_page)
        items = []
        for p in preds:
            items.append({
                "id": p.id,
                "text": p.text,
                "prediction": 'real' if p.prediction == 0 else 'fake',
                "real_probability": round(p.real_probability, 4),
                "fake_probability": round(p.fake_probability, 4),
                "confidence": round(p.confidence, 2),
                "model_name": p.model_name,
                "model_version": p.model_version,
                "timestamp": p.timestamp.isoformat()
            })
    return jsonify({
        "page": page,
        "per_page": per_page,
        "total": total,
        "items": items
    })

@history_bp.route('/api/history/delete/<int:pred_id>', methods=['DELETE'])
@login_required
def api_delete_prediction(pred_id):
    with get_db() as db:
        pred = db.query(Prediction).filter(Prediction.id == pred_id).first()
        if not pred:
            return jsonify({"error": "Prediction not found"}), 404
        db.delete(pred)
        db.commit()
    return jsonify({"status": "deleted"})
