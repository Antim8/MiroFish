"""
MiroFish Backend - Flask Application Factory
"""

import os
import warnings

# Suppress multiprocessing resource_tracker warnings (from third-party libraries like transformers)
# Must be set before all other imports
warnings.filterwarnings("ignore", message=".*resource_tracker.*")

from flask import Flask, request
from flask_cors import CORS

from .config import Config
from .utils.logger import setup_logger, get_logger


def _recover_interrupted_tasks(logger, should_log):
    """Mark in-flight tasks and projects as FAILED after a server restart.

    TaskManager rehydrates from disk (Step 1), so any task still in
    PROCESSING state was interrupted.  Similarly, projects stuck in
    GRAPH_BUILDING are stale.  We mark them FAILED with a recognisable
    error so the frontend can offer a "Resume" button.
    """
    from .models.task import TaskManager, TaskStatus
    from .models.project import ProjectManager, ProjectStatus
    from .services.simulation_manager import SimulationManager, SimulationStatus

    restart_error = "Interrupted by server restart — resume available"

    # 1. Stale background tasks
    tm = TaskManager()
    recovered_tasks = 0
    recovered_reports = 0
    for task_data in tm.list_tasks():
        if task_data["status"] == TaskStatus.PROCESSING.value:
            tm.fail_task(task_data["task_id"], restart_error)
            recovered_tasks += 1
            # Also update the report's meta.json so the frontend knows it's resumable
            if task_data.get("task_type") == "report_generate":
                report_id = (task_data.get("metadata") or {}).get("report_id")
                if report_id:
                    import json as _json
                    meta_path = os.path.join(
                        os.path.dirname(__file__), '..', 'uploads', 'reports', report_id, 'meta.json'
                    )
                    meta_path = os.path.normpath(meta_path)
                    if os.path.exists(meta_path):
                        try:
                            with open(meta_path, 'r', encoding='utf-8') as _f:
                                _data = _json.load(_f)
                            if _data.get('status') not in ('completed', 'failed'):
                                _data['status'] = 'failed'
                                _data['error'] = restart_error
                                with open(meta_path, 'w', encoding='utf-8') as _f:
                                    _json.dump(_data, _f, ensure_ascii=False, indent=2)
                                recovered_reports += 1
                        except Exception:
                            pass

    # 2. Stale projects stuck in GRAPH_BUILDING
    recovered_projects = 0
    for project in ProjectManager.list_projects():
        if project.status == ProjectStatus.GRAPH_BUILDING:
            project.status = ProjectStatus.FAILED
            project.error = restart_error
            ProjectManager.save_project(project)
            recovered_projects += 1

    # 3. Stale simulations stuck in PREPARING
    recovered_sims = 0
    sim_mgr = SimulationManager()
    for sim_state in sim_mgr.list_simulations():
        if sim_state.status == SimulationStatus.PREPARING:
            sim_state.status = SimulationStatus.FAILED
            sim_state.error = restart_error
            sim_mgr._save_simulation_state(sim_state)
            recovered_sims += 1

    if should_log and (recovered_tasks or recovered_projects or recovered_sims or recovered_reports):
        logger.info(
            "Startup recovery: marked %d tasks, %d projects, %d simulations, %d reports "
            "as failed (restart-interrupted)",
            recovered_tasks, recovered_projects, recovered_sims, recovered_reports,
        )


def create_app(config_class=Config):
    """Flask application factory function"""
    app = Flask(__name__)
    app.config.from_object(config_class)

    # Configure JSON encoding: ensure Chinese displays directly (not as \uXXXX)
    # Flask >= 2.3 uses app.json.ensure_ascii, older versions use JSON_AS_ASCII config
    if hasattr(app, 'json') and hasattr(app.json, 'ensure_ascii'):
        app.json.ensure_ascii = False

    # Setup logging
    logger = setup_logger('mirofish')

    # Only print startup info in reloader subprocess (avoid printing twice in debug mode)
    is_reloader_process = os.environ.get('WERKZEUG_RUN_MAIN') == 'true'
    debug_mode = app.config.get('DEBUG', False)
    should_log_startup = not debug_mode or is_reloader_process

    if should_log_startup:
        logger.info("=" * 50)
        logger.info("MiroFish-Offline Backend starting...")
        logger.info("=" * 50)

    # Enable CORS
    CORS(app, resources={r"/api/*": {"origins": "*"}})

    # --- Initialize Neo4jStorage singleton (DI via app.extensions) ---
    from .storage import Neo4jStorage
    try:
        neo4j_storage = Neo4jStorage()
        app.extensions['neo4j_storage'] = neo4j_storage
        if should_log_startup:
            logger.info("Neo4jStorage initialized (connected to %s)", Config.NEO4J_URI)
    except Exception as e:
        logger.error("Neo4jStorage initialization failed: %s", e)
        # Store None so endpoints can return 503 gracefully
        app.extensions['neo4j_storage'] = None

    # Recover tasks/projects interrupted by a previous server shutdown
    _recover_interrupted_tasks(logger, should_log_startup)

    # Register simulation process cleanup function (ensure all simulation processes terminate on server shutdown)
    from .services.simulation_runner import SimulationRunner
    SimulationRunner.register_cleanup()
    if should_log_startup:
        logger.info("Simulation process cleanup function registered")

    # Request logging middleware
    @app.before_request
    def log_request():
        logger = get_logger('mirofish.request')
        logger.debug(f"Request: {request.method} {request.path}")
        if request.content_type and 'json' in request.content_type:
            logger.debug(f"Request body: {request.get_json(silent=True)}")

    @app.after_request
    def log_response(response):
        logger = get_logger('mirofish.request')
        logger.debug(f"Response: {response.status_code}")
        return response

    # Register blueprints
    from .api import graph_bp, simulation_bp, report_bp
    app.register_blueprint(graph_bp, url_prefix='/api/graph')
    app.register_blueprint(simulation_bp, url_prefix='/api/simulation')
    app.register_blueprint(report_bp, url_prefix='/api/report')

    # Health check
    @app.route('/health')
    def health():
        return {'status': 'ok', 'service': 'MiroFish-Offline Backend'}

    if should_log_startup:
        logger.info("MiroFish-Offline Backend startup complete")

    return app

