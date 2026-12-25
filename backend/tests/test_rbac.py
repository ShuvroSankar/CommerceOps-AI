import base64
import hashlib
import hmac
import json

import pytest
from fastapi import HTTPException

from app.rbac import ROLE_PERMISSIONS, ROLE_VISIBILITY, sign_demo_token, verify_demo_token


def test_role_permission_and_visibility_matrix():
    assert ROLE_PERMISSIONS["viewer"] == {"documents:search"}
    assert ROLE_VISIBILITY["viewer"] == ("public",)
    assert "chat:ask" in ROLE_PERMISSIONS["support_agent"]
    assert "analytics:view" in ROLE_PERMISSIONS["analyst"]
    assert ROLE_VISIBILITY["admin"] == ("public", "internal", "restricted")


def test_valid_signed_token_verifies(monkeypatch):
    monkeypatch.setenv("DEMO_TOKEN_SECRET", "test-demo-secret-at-least-32-bytes")
    context = verify_demo_token(sign_demo_token("analyst"))
    assert context.role == "analyst"
    assert "analytics:view" in context.permissions
    assert context.allowed_visibility == ("public", "internal")


def test_forged_token_is_rejected(monkeypatch):
    monkeypatch.setenv("DEMO_TOKEN_SECRET", "test-demo-secret-at-least-32-bytes")
    token = sign_demo_token("admin")
    payload, signature = token.split(".")
    forged = payload[:-1] + ("A" if payload[-1] != "A" else "B")
    with pytest.raises(HTTPException) as error:
        verify_demo_token(forged + "." + signature)
    assert error.value.status_code == 401


def test_expired_token_is_rejected(monkeypatch):
    monkeypatch.setenv("DEMO_TOKEN_SECRET", "test-demo-secret-at-least-32-bytes")
    token = sign_demo_token("admin", now=1, ttl=1)
    with pytest.raises(HTTPException) as error:
        verify_demo_token(token)
    assert error.value.status_code == 401


def test_supplied_token_fails_closed_without_secret(monkeypatch):
    monkeypatch.delenv("DEMO_TOKEN_SECRET", raising=False)
    with pytest.raises(HTTPException) as error:
        verify_demo_token("anything.invalid")
    assert error.value.status_code == 503


def test_absent_token_defaults_to_viewer():
    from app.rbac import get_demo_context

    context = get_demo_context(None)
    assert context.role == "viewer"
    assert context.allowed_visibility == ("public",)


def test_whitespace_only_supplied_token_is_rejected():
    from app.rbac import get_demo_context

    with pytest.raises(HTTPException) as error:
        get_demo_context("   ")
    assert error.value.status_code == 401


@pytest.mark.parametrize("value", [" ", "abc=", "abc+", "abc/"])
def test_invalid_base64url_segment_is_rejected(value):
    from app.rbac import _decode_segment

    with pytest.raises(ValueError):
        _decode_segment(value)


def test_noncanonical_signature_encoding_is_rejected(monkeypatch):
    monkeypatch.setenv("DEMO_TOKEN_SECRET", "test-demo-secret-at-least-32-bytes")
    token = sign_demo_token("admin")
    payload, signature = token.split(".")

    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    last_index = alphabet.index(signature[-1])

    # SHA-256 signatures encode to 43 Base64URL characters.
    # The final character has two unused low bits.
    noncanonical_signature = signature[:-1] + alphabet[last_index ^ 1]

    with pytest.raises(HTTPException) as error:
        verify_demo_token(payload + "." + noncanonical_signature)

    assert error.value.status_code == 401
