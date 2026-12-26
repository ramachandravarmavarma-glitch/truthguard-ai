from flask import Blueprint, render_template, request, jsonify
from ml.train import train_model

training_bp = Blueprint('training', __name__)

@training_bp.route('/training')
def training_page():
    return render_template('training.html')

@training_bp.route('/api/train', methods=['POST'])
def api_train():
    # Expected JSON payload with optional hyper‑parameters
    data = request.get_json() or {}
    # Extract parameters with defaults matching train_model signature
    test_size = float(data.get('test_size', 0.2))
    raw_hl = data.get('hidden_layers', [100])
    if isinstance(raw_hl, str):
        try:
            hidden_layers = tuple(int(x.strip()) for x in raw_hl.split(',') if x.strip())
        except Exception:
            hidden_layers = (100,)
    elif isinstance(raw_hl, (list, tuple)):
        hidden_layers = tuple(int(x) for x in raw_hl)
    else:
        hidden_layers = (100,)
    activation = data.get('activation', 'relu')
    solver = data.get('solver', 'adam')
    alpha = float(data.get('alpha', 0.0001))
    learning_rate_init = float(data.get('learning_rate_init', 0.001))
    max_iter = int(data.get('max_iter', 200))
    batch_size = data.get('batch_size', 'auto')
    # Optional custom dataset path – client can upload first and then pass its filename
    dataset_path = data.get('dataset_path')
    try:
        result = train_model(
            dataset_path=dataset_path,
            test_size=test_size,
            hidden_layers=hidden_layers,
            activation=activation,
            solver=solver,
            alpha=alpha,
            learning_rate_init=learning_rate_init,
            max_iter=max_iter,
            batch_size=batch_size,
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    # Store training run info in DB
    from database import get_db
    from database.models import TrainingRun
    with get_db() as db:
        tr = TrainingRun(
            model_name='mlp',
            accuracy=result['metrics']['accuracy'],
            precision=result['metrics']['precision'],
            recall=result['metrics']['recall'],
            f1_score=result['metrics']['f1_score'],
            training_time=result['training_time_sec'],
            dataset_size=result['dataset_stats']['total_records']
        )
        db.add(tr)
        db.commit()
    return jsonify({
        "status": "success",
        "metrics": result['metrics'],
        "confusion_matrix": result['confusion_matrix'],
        "classification_report": result['classification_report'],
        "roc_auc": result['roc_auc']
    })
