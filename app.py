
from pathlib import Path

import pandas as pd

from flask import (
    Flask,
    render_template,
    redirect,
    url_for,
    flash,
    send_from_directory
)

from flask_login import (
    LoginManager,
    login_user,
    logout_user,
    login_required,
    current_user
)

from flask_wtf.csrf import CSRFProtect

from config import Config
from models import db, bcrypt, User
from forms import RegistrationForm, LoginForm


# ==================================================
# APPLICATION CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

OUTPUTS_DIR = BASE_DIR / "outputs"
TABLES_DIR = OUTPUTS_DIR / "tables"
GRAPHS_DIR = OUTPUTS_DIR / "graphs"
ANIMATIONS_DIR = OUTPUTS_DIR / "animations"

app = Flask(__name__)
app.config.from_object(Config)

# Security and database extensions
csrf = CSRFProtect(app)

db.init_app(app)
bcrypt.init_app(app)


# ==================================================
# LOGIN MANAGEMENT
# ==================================================

login_manager = LoginManager()

login_manager.init_app(app)
login_manager.login_view = "login"
login_manager.login_message = (
    "Please log in to access the research dashboard."
)
login_manager.login_message_category = "warning"


@login_manager.user_loader
def load_user(user_id):
    try:
        return db.session.get(User, int(user_id))
    except (ValueError, TypeError):
        return None


# ==================================================
# DATA READING FUNCTIONS
# ==================================================

def read_csv_file(filename, folder=TABLES_DIR):
    """Read a CSV file safely."""

    file_path = folder / filename

    if not file_path.is_file():
        return pd.DataFrame()

    try:
        return pd.read_csv(file_path)

    except (
        OSError,
        pd.errors.ParserError,
        UnicodeDecodeError,
        ValueError
    ):
        app.logger.exception(
            "Unable to read CSV file: %s", file_path
        )
        return pd.DataFrame()


def get_dataset_summary():
    """Generate the main dataset summary."""

    data = read_csv_file(
        "condition_labeled_dataset.csv"
    )

    if data.empty:
        return {
            "total_records": 0,
            "matched_records": 0,
            "unmatched_records": 0,
            "participants": 0
        }

    # The actual condition column is temperature_condition.
    matched = 0

    if "temperature_condition" in data.columns:
        matched = int(
            data["temperature_condition"].notna().sum()
        )

    participants = 0

    if "participant id" in data.columns:
        participants = int(
            data["participant id"].nunique()
        )

    return {
        "total_records": int(len(data)),
        "matched_records": matched,
        "unmatched_records": int(len(data) - matched),
        "participants": participants
    }


def get_graph_files():
    """Find available static graph files."""

    filenames = [
        "01_temperature_distribution.png",
        "02_mean_esophageal_temperature.png",
        "03_mae_comparison.png",
        "04_rmse_comparison.png",
        "05_phase_mae_comparison.png"
    ]

    return [
        filename
        for filename in filenames
        if (GRAPHS_DIR / filename).is_file()
    ]


def get_animation_files():
    """Find available interactive animation files."""

    filenames = [
        "01_animated_temperature_readings.html",
        "02_animated_prediction_errors.html"
    ]

    return [
        filename
        for filename in filenames
        if (ANIMATIONS_DIR / filename).is_file()
    ]


# ==================================================
# HOME PAGE
# ==================================================

@app.route("/")
def home():

    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    return render_template("home.html")


# ==================================================
# USER REGISTRATION
# ==================================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    form = RegistrationForm()

    if form.validate_on_submit():

        username = form.username.data.strip()
        email = form.email.data.strip().lower()

        existing_user = User.query.filter(
            (User.username == username) |
            (User.email == email)
        ).first()

        if existing_user:

            flash(
                "Username or email is already registered.",
                "danger"
            )

            return render_template(
                "register.html",
                form=form
            )

        user = User(
            username=username,
            email=email
        )

        user.set_password(form.password.data)

        try:

            db.session.add(user)
            db.session.commit()

            flash(
                "Account created successfully! You can now log in.",
                "success"
            )

            return redirect(url_for("login"))

        except Exception:

            db.session.rollback()

            app.logger.exception(
                "Registration failed."
            )

            flash(
                "Unable to create your account. Please try again.",
                "danger"
            )

    return render_template(
        "register.html",
        form=form
    )


# ==================================================
# USER LOGIN
# ==================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    form = LoginForm()

    if form.validate_on_submit():

        email = form.email.data.strip().lower()

        user = User.query.filter_by(
            email=email
        ).first()

        if user and user.check_password(
            form.password.data
        ):

            login_user(user)

            flash(
                "Welcome back!",
                "success"
            )

            return redirect(url_for("dashboard"))

        flash(
            "Invalid email or password.",
            "danger"
        )

    return render_template(
        "login.html",
        form=form
    )


# ==================================================
# USER LOGOUT
# ==================================================

@app.route("/logout", methods=["POST"])
@login_required
def logout():

    logout_user()

    flash(
        "You have been logged out successfully.",
        "info"
    )

    return redirect(url_for("home"))


# ==================================================
# MAIN RESEARCH DASHBOARD
# ==================================================

@app.route("/dashboard")
@login_required
def dashboard():

    summary = get_dataset_summary()

    statistics = read_csv_file(
        "matched_descriptive_statistics.csv"
    )

    cleaning_summary = read_csv_file(
        "cleaning_summary.csv"
    )

    condition_summary = read_csv_file(
        "temperature_condition_summary.csv"
    )

    graphs = get_graph_files()

    animations = get_animation_files()

    return render_template(
        "dashboard.html",

        summary=summary,

        statistics=statistics.to_dict(
            orient="records"
        ),

        cleaning_summary=cleaning_summary.to_dict(
            orient="records"
        ),

        condition_summary=condition_summary.to_dict(
            orient="records"
        ),

        graphs=graphs,

        animations=animations
    )


# ==================================================
# DATASET EXPLORER
# ==================================================

@app.route("/analysis")
@login_required
def analysis():

    data = read_csv_file(
        "condition_labeled_dataset.csv"
    )

    if data.empty:

        columns = []
        records = []
        total_records = 0

    else:

        columns = data.columns.tolist()

        records = (
            data.head(100)
            .fillna("")
            .to_dict(orient="records")
        )

        total_records = len(data)

    return render_template(
        "analysis.html",
        columns=columns,
        records=records,
        total_records=total_records
    )


# ==================================================
# RESEARCH METHODOLOGY
# ==================================================

@app.route("/methodology")
@login_required
def methodology():

    return render_template(
        "methodology.html"
    )


# ==================================================
# STATIC GRAPH FILES
# ==================================================

@app.route("/graphs/<path:filename>")
@login_required
def serve_graph(filename):

    return send_from_directory(
        GRAPHS_DIR,
        filename
    )


# ==================================================
# INTERACTIVE ANIMATION FILES
# ==================================================

@app.route("/animations/<path:filename>")
@login_required
def serve_animation(filename):

    return send_from_directory(
        ANIMATIONS_DIR,
        filename
    )


# ==================================================
# DATABASE INITIALIZATION
# ==================================================

with app.app_context():

    db.create_all()

    app.logger.info(
        "Database initialized successfully."
    )


# ==================================================
# APPLICATION STATUS
# ==================================================

@app.route("/health")
def health():

    return {
        "application": "BIO-03 Thermal Calibration",
        "status": "running"
    }, 200


# ==================================================
# RUN FLASK APPLICATION
# ==================================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
