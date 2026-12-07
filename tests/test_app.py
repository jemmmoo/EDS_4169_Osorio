
import os
import tempfile

# Configure a separate database BEFORE importing the Flask app.
TEST_DATABASE_PATH = os.path.join(
    tempfile.gettempdir(),
    "bio03_pytest_users.db"
)

os.environ["SQLALCHEMY_DATABASE_URI"] = (
    f"sqlite:///{TEST_DATABASE_PATH}"
)

from app import app
from models import db, User

import pytest


@pytest.fixture
def client():
    app.config.update(
        TESTING=True,
        WTF_CSRF_ENABLED=False,
        SECRET_KEY="test-secret-key"
    )

    with app.app_context():
        db.drop_all()
        db.create_all()

    yield app.test_client()

    with app.app_context():
        db.session.remove()
        db.drop_all()


def create_test_user():
    user = User(
        username="testuser",
        email="test@example.com"
    )

    user.set_password("password123")

    db.session.add(user)
    db.session.commit()

    return user


# 1. Homepage
def test_homepage(client):
    response = client.get("/")
    assert response.status_code == 200


# 2. Registration
def test_registration(client):
    response = client.post(
        "/register",
        data={
            "username": "newuser",
            "email": "new@example.com",
            "password": "password123",
            "confirm_password": "password123"
        },
        follow_redirects=True
    )

    assert response.status_code == 200

    with app.app_context():
        user = User.query.filter_by(
            email="new@example.com"
        ).first()

        assert user is not None


# 3. Duplicate registration
def test_duplicate_registration(client):
    with app.app_context():
        create_test_user()

    response = client.post(
        "/register",
        data={
            "username": "testuser",
            "email": "test@example.com",
            "password": "password123",
            "confirm_password": "password123"
        }
    )

    assert response.status_code == 200
    assert b"already registered" in response.data


# 4. Valid login
def test_login(client):
    with app.app_context():
        create_test_user()

    response = client.post(
        "/login",
        data={
            "email": "test@example.com",
            "password": "password123"
        },
        follow_redirects=True
    )

    assert response.status_code == 200
    assert b"Dashboard" in response.data


# 5. Invalid login
def test_invalid_login(client):
    with app.app_context():
        create_test_user()

    response = client.post(
        "/login",
        data={
            "email": "test@example.com",
            "password": "wrongpassword"
        }
    )

    assert response.status_code == 200
    assert b"Invalid email or password" in response.data


# 6. Dashboard requires login
def test_dashboard_requires_login(client):
    response = client.get("/dashboard")

    assert response.status_code == 302
    assert "/login" in response.location


# 7. Dashboard access after login
def test_dashboard_after_login(client):
    with app.app_context():
        create_test_user()

    client.post(
        "/login",
        data={
            "email": "test@example.com",
            "password": "password123"
        }
    )

    response = client.get("/dashboard")
    assert response.status_code == 200


# 8. Analysis page access
def test_analysis_page(client):
    with app.app_context():
        create_test_user()

    client.post(
        "/login",
        data={
            "email": "test@example.com",
            "password": "password123"
        }
    )

    response = client.get("/analysis")
    assert response.status_code == 200


# 9. Methodology page access
def test_methodology_page(client):
    with app.app_context():
        create_test_user()

    client.post(
        "/login",
        data={
            "email": "test@example.com",
            "password": "password123"
        }
    )

    response = client.get("/methodology")
    assert response.status_code == 200


# 10. Logout
def test_logout(client):
    with app.app_context():
        create_test_user()

    client.post(
        "/login",
        data={
            "email": "test@example.com",
            "password": "password123"
        }
    )

    response = client.post(
        "/logout",
        follow_redirects=True
    )

    assert response.status_code == 200

    dashboard_response = client.get("/dashboard")
    assert dashboard_response.status_code == 302
