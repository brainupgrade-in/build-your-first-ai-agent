"""
Pytest configuration and shared fixtures for AI Agent tests.
"""

import os
import sys
import pytest
from unittest.mock import MagicMock, patch

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def mock_env_api_key(monkeypatch):
    """Set up mock API key for tests."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key-12345")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-key-12345")
    monkeypatch.setenv("OPENWEATHERMAP_API_KEY", "test-weather-key-12345")


@pytest.fixture
def mock_llm_response():
    """Create a mock LLM response."""
    mock_response = MagicMock()
    mock_response.content = "Final Answer: Test response"
    return mock_response


@pytest.fixture
def sample_conversation_history():
    """Sample conversation history for testing memory."""
    return [
        {"human": "My name is Rajesh", "assistant": "Nice to meet you, Rajesh!"},
        {"human": "What is 2+2?", "assistant": "2+2 equals 4."},
    ]


@pytest.fixture
def empty_conversation_history():
    """Empty conversation history."""
    return []
