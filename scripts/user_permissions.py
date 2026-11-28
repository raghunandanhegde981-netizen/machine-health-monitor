"""User permissions and session management for Phase 11.

Provides lightweight user account management and permission routing
for multi-user access to the Machine Health Monitor application.

Note: This is a simplified implementation for demonstration purposes.
In a production environment, a proper user database and authentication
system would be used.
"""

from __future__ import annotations

import json
import os
import getpass
from pathlib import Path
from typing import Any, Dict, Optional, Literal


# User data directory
USER_DIR = Path("data/user_sessions")
USER_DIR.mkdir(parents=True, exist_ok=True)

# Default permissions by role
ROLE_PERMISSIONS: Dict[str, Dict[str, bool]] = {
    "admin": {
        "view_assessments": True,
        "create_assessments": True,
        "edit_assessments": True,
        "delete_assessments": True,
        "manage_users": True,
        "export_data": True,
        "view_analytics": True,
    },
    "analyst": {
        "view_assessments": True,
        "create_assessments": True,
        "edit_assessments": False,
        "delete_assessments": False,
        "manage_users": False,
        "export_data": True,
        "view_analytics": True,
    },
    "operator": {
        "view_assessments": True,
        "create_assessments": False,
        "edit_assessments": False,
        "delete_assessments": False,
        "manage_users": False,
        "export_data": False,
        "view_analytics": True,
    },
}


class UserSession:
    """Represents a user session with permissions."""

    def __init__(self, username: str, role: str = "operator") -> None:
        self.username = username
        self.role = role
        self.permissions = ROLE_PERMISSIONS.get(role, ROLE_PERMISSIONS["operator"]).copy()
        self.login_time = __import__("datetime").datetime.now()
        self.session_file = USER_DIR / f"{username}_session.json"
        self._load()

    def _load(self) -> None:
        """Load session data from file if it exists."""
        if self.session_file.exists():
            try:
                with open(self.session_file, "r") as f:
                    data = json.load(f)
                    self.login_time = __import__("datetime").datetime.fromisoformat(
                        data.get("login_time", str(self.login_time)))
            except (json.JSONDecodeError, ValueError):
                pass  # Keep default values

    def _save(self) -> None:
        """Save session data to file."""
        try:
            with open(self.session_file, "w") as f:
                json.dump({
                    "username": self.username,
                    "role": self.role,
                    "login_time": self.login_time.isoformat(),
                }, f, indent=2)
        except OSError:
            pass  # Non-fatal if we can't save

    def has_permission(self, permission: str) -> bool:
        """Check if current user has a specific permission."""
        return self.permissions.get(permission, False)

    def can(self, *permissions: str) -> bool:
        """Check if current user has ALL of the given permissions."""
        return all(self.has_permission(p) for p in permissions)

    def upgrade_role(self, new_role: str) -> bool:
        """Upgrade user role if permitted."""
        # Admin can upgrade any role; others cannot
        if self.role == "admin" or self.username == "admin":
            self.role = new_role
            self.permissions = ROLE_PERMISSIONS.get(new_role, ROLE_PERMISSIONS["operator"]).copy()
            self._save()
            return True
        return False

    def __repr__(self) -> str:
        return f"<UserSession username={self.username} role={self.role}>"


class UserManager:
    """Manages user accounts and sessions."""

    @staticmethod
    def list_users() -> list[dict]:
        """List all user session files."""
        users = []
        if USER_DIR.exists():
            for f in USER_DIR.glob("*_session.json"):
                try:
                    with open(f, "r") as fh:
                        data = json.load(fh)
                        users.append({
                            "username": data.get("username", f.stem.replace("_session", "")),
                            "role": data.get("role", "operator"),
                            "login_time": data.get("login_time", "unknown"),
                        })
                except (json.JSONDecodeError, OSError):
                    pass
        return users

    @staticmethod
    def create_user(username: str, role: str = "operator") -> UserSession:
        """Create a new user session."""
        session = UserSession(username, role)
        session._save()
        return session

    @staticmethod
    def authenticate(username: str, password: str) -> Optional[UserSession]:
        """Authenticate a user (simplified - checks if user exists)."""
        # In a real app, this would verify credentials against a database
        users = UserManager.list_users()
        if any(u["username"] == username for u in users):
            return UserSession(username)
        # Allow creation on first login
        return UserSession.create_user(username)


def current_user() -> UserSession:
    """Get the current user session (checks for stored session)."""
    # Check for stored session
    session_file = USER_DIR / "current_user.json"
    if session_file.exists():
        try:
            with open(session_file, "r") as f:
                data = json.load(f)
                session = UserSession(data["username"], data.get("role", "operator"))
                session._load()
                return session
        except (json.JSONDecodeError, OSError):
            pass

    # No stored session - prompt for login
    username = input("Username: ")
    # Simplified: just create a session without password check
    session = UserManager.authenticate(username, "")
    if session and session.username:
        # Store current user
        try:
            with open(USER_DIR / "current_user.json", "w") as f:
                json.dump({
                    "username": session.username,
                    "role": session.role,
                }, f, indent=2)
        except OSError:
            pass
        return session

    # Default operator session
    return UserSession("operator")


def check_access(permission: str) -> bool:
    """Check if current user has access to a feature."""
    return current_user().has_permission(permission)


def require_permission(permission: str) -> bool:
    """Require a permission - returns True if allowed, shows error if not."""
    if current_user().has_permission(permission):
        return True
    st_error = __import__("streamlit").error if __import__("streamlit").exists() else print
    st_error(f"Access denied: {permission} required (role: {current_user().role})")
    return False


# Convenience constants
ADMIN_ROLE = "admin"
ANALYST_ROLE = "analyst"
OPERATOR_ROLE = "operator"


if __name__ == "__main__":
    # CLI test
    print("User Manager CLI Test")
    print("=" * 40)

    # List existing users
    users = UserManager.list_users()
    print(f"Existing users: {len(users)}")
    for u in users:
        print(f"  - {u['username']} ({u['role']})")

    # Create a test user
    print("\nCreating test user 'testuser' as analyst...")
    test_user = UserManager.create_user("testuser", "analyst")
    print(f"Created: {test_user.username} ({test_user.role})")

    # Check permissions
    print(f"\n'view_assessments': {test_user.has_permission('view_assessments')}")
    print(f"'create_assessments': {test_user.has_permission('create_assessments')}")
    print(f"'edit_assessments': {test_user.has_permission('edit_assessments')}")

    # Upgrade role
    print(f"\nUpgrading to admin role...")
    test_user.upgrade_role("admin")
    print(f"New role: {test_user.role}")
    print(f"'manage_users': {test_user.has_permission('manage_users')}")

    # List users again
    users = UserManager.list_users()
    print(f"\nUsers after upgrades: {len(users)}")