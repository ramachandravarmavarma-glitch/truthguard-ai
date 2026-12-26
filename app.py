import os
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning, module='numpy')
from flask import Flask, redirect, url_for, current_app
from dotenv import load_dotenv
from werkzeug.utils import secure_filename
import threading

# Load environment variables
load_dotenv()

# Global dict to store training task status
training_tasks = {}

def create_app():
    app = Flask(__name__, instance_relative_config=True, static_folder='static', template_folder='templates')
    app.config.from_mapping(
        SECRET_KEY=os.getenv('SECRET_KEY', 'dev'),
        DATABASE=os.path.join(app.instance_path, 'truthguard.db'),
        UPLOAD_FOLDER=os.path.join(app.root_path, 'data', 'raw'),
        MAX_CONTENT_LENGTH=5 * 1024 * 1024,  # 5 MB limit for uploads
        ALLOWED_EXTENSIONS={'csv'},
    )

    # Ensure instance folder exists
    try:
        os.makedirs(app.instance_path, exist_ok=True)
    except OSError:
        pass

    # Initialize database
    from database import init_db
    with app.app_context():
        init_db()

    # Initialize Flask-Login
    from flask_login import LoginManager
    from database.models import User
    from database import get_db

    login_manager = LoginManager()
    login_manager.login_view = 'auth.login'
    login_manager.init_app(app)
    app.login_manager = login_manager

    @login_manager.user_loader
    def load_user(user_id):
        try:
            with get_db() as db:
                return db.get(User, int(user_id))
        except Exception:
            return None

    # Register blueprints
    from routes.dashboard import dashboard_bp
    from routes.prediction import prediction_bp
    from routes.training import training_bp
    from routes.dataset import dataset_bp
    # from routes.analytics import analytics_bp
    # from routes.model_lab import model_lab_bp
    from routes.auth import auth_bp
    from routes.history import history_bp
    # from routes.about import about_bp

    app.register_blueprint(dashboard_bp)
    app.register_blueprint(prediction_bp)
    app.register_blueprint(training_bp)
    app.register_blueprint(dataset_bp)
    # app.register_blueprint(analytics_bp)
    # app.register_blueprint(model_lab_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(history_bp)
    # app.register_blueprint(about_bp)

    @app.route('/')
    def index():
        return redirect(url_for('dashboard.dashboard'))

    @app.errorhandler(404)
    def page_not_found(e):
        return "Page not found", 404

    # Expose training task dict via app context
    app.training_tasks = training_tasks

    return app

if __name__ == '__main__':
    app = create_app()
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
