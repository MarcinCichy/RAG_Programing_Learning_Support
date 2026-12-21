"""Offline guard: no test in this repository may create an external connection."""
import socket

import pytest


@pytest.fixture(autouse=True)
def isolate_api_usage(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_API_USAGE_FILE", str(tmp_path / "usage.json"))
    for key in ("RAG_API_INPUT_USD_PER_MILLION", "RAG_API_OUTPUT_USD_PER_MILLION",
                "RAG_API_PRICE_MODEL", "RAG_API_MONTHLY_WARNING_USD"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Network access is forbidden in offline tests")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
