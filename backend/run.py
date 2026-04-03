"""
MiroFish Backend Entry Point
"""

import os
import sys

# Parse --quiet / -q BEFORE other imports so logger.py reads the env var on first setup
if '-q' in sys.argv or '--quiet' in sys.argv:
    os.environ['MIROFISH_LOG_QUIET'] = '1'

# Solve Windows console Chinese character encoding issue: set UTF-8 encoding before all imports
if sys.platform == 'win32':
    # Set environment variable to ensure Python uses UTF-8
    os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
    # Reconfigure standard output stream to UTF-8
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# Add project root directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import create_app
from app.config import Config


def main():
    """Main function"""
    import argparse
    parser = argparse.ArgumentParser(description='MiroFish Backend')
    parser.add_argument('-q', '--quiet', action='store_true',
                        help='Only show WARNING and above in console output (DEBUG/INFO are suppressed)')
    parser.add_argument('--dev', action='store_true',
                        help='Enable Flask debug mode with hot reload (off by default)')
    args = parser.parse_args()

    # Validate configuration
    errors = Config.validate()
    if errors:
        print("Configuration errors:")
        for err in errors:
            print(f"  - {err}")
        print("\nPlease check configuration in .env file")
        sys.exit(1)

    # Create application
    app = create_app()

    # In quiet mode, also silence Werkzeug's per-request access logs (GET /... 200)
    if os.environ.get('MIROFISH_LOG_QUIET') == '1':
        import logging
        logging.getLogger('werkzeug').setLevel(logging.WARNING)

    # Get runtime configuration
    host = os.environ.get('FLASK_HOST', '0.0.0.0')
    port = int(os.environ.get('FLASK_PORT', 5001))
    debug = args.dev  # hot reload only with --dev; FLASK_DEBUG env var no longer controls this

    # Start service
    app.run(host=host, port=port, debug=debug, threaded=True)


if __name__ == '__main__':
    main()

