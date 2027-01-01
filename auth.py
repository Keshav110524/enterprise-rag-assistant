import os
import hmac
import hashlib
from datetime import datetime, timedelta, timezone
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import jwt

JWT_ALGORITHM = "HS256"
JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "480"))

security = HTTPBearer(auto_error=False)


def _get_jwt_secret() -> str:
    app_env = os.getenv("APP_ENV", "production").lower()
    secret = os.getenv("JWT_SECRET_KEY", "").strip()
    if len(secret) < 16:
        if app_env == "development":
            return "dev-only-insecure-rag-secret-key-do-not-use-in-prod"
        raise RuntimeError("JWT_SECRET_KEY must be set (>=16 chars) when APP_ENV != development.")
    return secret


def hash_password(password: str, salt: str) -> str:
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return dk.hex()


def verify_password(plain_password: str, salt: str, stored_hash: str) -> bool:
    computed = hash_password(plain_password, salt)
    return hmac.compare_digest(computed, stored_hash)


def _get_users_store() -> dict[str, dict]:
    raw_users = [
        ("analyst", os.getenv("DEMO_ANALYST_PASS", "Analyst@123"), "analyst", "Aarav Sharma (Analyst)"),
        ("manager", os.getenv("DEMO_MANAGER_PASS", "Manager@123"), "manager", "Neha Verma (Compliance Manager)"),
        ("executive", os.getenv("DEMO_EXEC_PASS", "Exec@123"), "executive", "Rohan Mehta (Executive)"),
        ("admin", os.getenv("DEMO_ADMIN_PASS", "Admin@123"), "admin", "Keshav Gupta (System Admin)"),
    ]
    store = {}
    for username, pwd, role, full_name in raw_users:
        salt = f"rag-salt-{username}"
        store[username] = {
            "username": username,
            "role": role,
            "full_name": full_name,
            "salt": salt,
            "password_hash": hash_password(pwd, salt),
        }
    return store


def authenticate_user(username: str, password: str) -> dict | None:
    user = _get_users_store().get(username.strip().lower())
    if not user:
        return None
    if not verify_password(password, user["salt"], user["password_hash"]):
        return None
    return {
        "username": user["username"],
        "role": user["role"],
        "full_name": user["full_name"],
    }


def create_access_token(user: dict) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user["username"],
        "name": user["full_name"],
        "role": user["role"],
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=JWT_EXPIRE_MINUTES)).timestamp()),
    }
    return jwt.encode(payload, _get_jwt_secret(), algorithm=JWT_ALGORITHM)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> dict:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        payload = jwt.decode(credentials.credentials, _get_jwt_secret(), algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token expired. Please login again.")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid authentication token.")

    return {
        "username": payload["sub"],
        "full_name": payload["name"],
        "role": payload["role"],
    }


def require_roles(*allowed_roles: str):
    allowed = {r.lower() for r in allowed_roles}

    def _checker(current_user: dict = Depends(get_current_user)) -> dict:
        if current_user["role"].lower() not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{current_user['role']}' is not authorized for this action.",
            )
        return current_user

    return _checker