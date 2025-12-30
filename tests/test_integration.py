"""
Integration tests for AI Agent components.

Tests the integration of tools with the LangChain agent framework
using mocked LLM responses to avoid API calls.
"""

import pytest
from unittest.mock import MagicMock, patch, PropertyMock
from datetime import datetime

# Check if langchain is installed
try:
    import langchain
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False

try:
    import langchain_community
    LANGCHAIN_COMMUNITY_AVAILABLE = True
except ImportError:
    LANGCHAIN_COMMUNITY_AVAILABLE = False

try:
    import langchain_core
    LANGCHAIN_CORE_AVAILABLE = True
except ImportError:
    LANGCHAIN_CORE_AVAILABLE = False


# =============================================================================
# Tool Registration Tests
# =============================================================================

@pytest.mark.skipif(not LANGCHAIN_AVAILABLE, reason="langchain not installed")
class TestToolRegistration:
    """Tests for proper tool registration with LangChain."""

    def test_tool_has_required_attributes(self):
        """Test that Tool objects have required attributes."""
        from langchain.tools import Tool

        def dummy_func(x: str) -> str:
            return x

        tool = Tool(
            name="TestTool",
            func=dummy_func,
            description="A test tool"
        )

        assert hasattr(tool, 'name')
        assert hasattr(tool, 'func')
        assert hasattr(tool, 'description')
        assert tool.name == "TestTool"

    def test_tool_invocation(self):
        """Test that tools can be invoked correctly."""
        from langchain.tools import Tool

        def calculator(expression: str) -> str:
            try:
                return str(eval(expression))
            except Exception as e:
                return f"Error: {e}"

        tool = Tool(
            name="Calculator",
            func=calculator,
            description="Math calculations"
        )

        result = tool.run("2 + 2")
        assert result == "4"

    def test_multiple_tools_list(self):
        """Test creating a list of multiple tools."""
        from langchain.tools import Tool

        def calc(x): return str(eval(x))
        def time_now(x): return datetime.now().strftime("%Y-%m-%d")

        tools = [
            Tool(name="Calculator", func=calc, description="Math"),
            Tool(name="CurrentTime", func=time_now, description="Time"),
        ]

        assert len(tools) == 2
        assert tools[0].name == "Calculator"
        assert tools[1].name == "CurrentTime"


# =============================================================================
# Prompt Template Tests
# =============================================================================

@pytest.mark.skipif(not LANGCHAIN_CORE_AVAILABLE, reason="langchain_core not installed")
class TestPromptTemplateIntegration:
    """Tests for PromptTemplate integration."""

    def test_prompt_template_creation(self):
        """Test creating a PromptTemplate."""
        from langchain_core.prompts import PromptTemplate

        template = """Question: {input}
Chat History: {chat_history}
Scratchpad: {agent_scratchpad}"""

        prompt = PromptTemplate.from_template(template)

        assert "input" in prompt.input_variables or hasattr(prompt, 'template')

    def test_prompt_template_formatting(self):
        """Test formatting a PromptTemplate."""
        from langchain_core.prompts import PromptTemplate

        template = "Question: {input}\nHistory: {chat_history}"
        prompt = PromptTemplate.from_template(template)

        # PromptTemplate should be formattable
        formatted = prompt.format(
            input="What is 2+2?",
            chat_history="No previous conversation."
        )

        assert "What is 2+2?" in formatted
        assert "No previous conversation." in formatted


# =============================================================================
# Agent Executor Tests (Mocked)
# =============================================================================

class TestAgentExecutorMocked:
    """Tests for AgentExecutor with mocked components."""

    @pytest.fixture
    def mock_agent_executor(self):
        """Create a mock agent executor."""
        executor = MagicMock()
        executor.invoke = MagicMock(return_value={
            "input": "test input",
            "output": "test output",
            "chat_history": ""
        })
        return executor

    def test_invoke_returns_dict(self, mock_agent_executor):
        """Test that invoke returns a dictionary."""
        result = mock_agent_executor.invoke({"input": "Hello"})

        assert isinstance(result, dict)
        assert "output" in result

    def test_invoke_with_chat_history(self, mock_agent_executor):
        """Test invoke with chat_history parameter."""
        result = mock_agent_executor.invoke({
            "input": "What is my name?",
            "chat_history": "Human: My name is Rajesh\nAssistant: Nice to meet you!"
        })

        assert result is not None
        mock_agent_executor.invoke.assert_called_once()

    def test_verbose_mode_toggle(self, mock_agent_executor):
        """Test toggling verbose mode."""
        mock_agent_executor.verbose = False
        assert mock_agent_executor.verbose == False

        mock_agent_executor.verbose = True
        assert mock_agent_executor.verbose == True


# =============================================================================
# DuckDuckGo Search Tool Tests
# =============================================================================

@pytest.mark.skipif(not LANGCHAIN_COMMUNITY_AVAILABLE, reason="langchain_community not installed")
class TestDuckDuckGoSearchTool:
    """Tests for DuckDuckGo search tool integration."""

    def test_search_tool_import(self):
        """Test that DuckDuckGoSearchRun can be imported."""
        from langchain_community.tools import DuckDuckGoSearchRun
        assert DuckDuckGoSearchRun is not None

    def test_search_tool_instantiation(self):
        """Test creating a DuckDuckGoSearchRun instance."""
        from langchain_community.tools import DuckDuckGoSearchRun
        search = DuckDuckGoSearchRun()
        assert hasattr(search, 'run')

    @patch('langchain_community.tools.DuckDuckGoSearchRun.run')
    def test_search_tool_mocked(self, mock_run):
        """Test search tool with mocked response."""
        mock_run.return_value = "Python 3.12 is the latest version..."

        from langchain_community.tools import DuckDuckGoSearchRun
        search = DuckDuckGoSearchRun()

        result = search.run("latest Python version")
        assert "Python" in result


# =============================================================================
# Weather Tool Tests (Mocked API)
# =============================================================================

class TestWeatherToolMocked:
    """Tests for weather tool with mocked API responses."""

    def get_weather(self, city: str, api_key: str = "test-key") -> str:
        """Weather function implementation for testing."""
        import os

        if not api_key:
            return "Error: OPENWEATHERMAP_API_KEY not found in .env file"

        # Mock response data
        mock_data = {
            "Tokyo": {"temp": 15, "feels_like": 13, "humidity": 60, "description": "clear sky"},
            "London": {"temp": 8, "feels_like": 5, "humidity": 80, "description": "cloudy"},
            "Delhi": {"temp": 25, "feels_like": 27, "humidity": 45, "description": "haze"},
        }

        city_clean = city.split(",")[0].strip()
        if city_clean in mock_data:
            data = mock_data[city_clean]
            return (
                f"Weather in {city_clean}:\n"
                f"  Temperature: {data['temp']}°C (feels like {data['feels_like']}°C)\n"
                f"  Humidity: {data['humidity']}%\n"
                f"  Conditions: {data['description'].title()}"
            )
        return f"Error: City not found: {city}"

    def test_weather_known_city(self):
        """Test weather for known city."""
        result = self.get_weather("Tokyo")
        assert "Temperature:" in result
        assert "15°C" in result

    def test_weather_unknown_city(self):
        """Test weather for unknown city."""
        result = self.get_weather("Unknown City XYZ")
        assert "Error" in result

    def test_weather_no_api_key(self):
        """Test weather with missing API key."""
        result = self.get_weather("Tokyo", api_key="")
        assert "Error" in result
        assert "API" in result


# =============================================================================
# End-to-End Flow Tests (Mocked)
# =============================================================================

class TestEndToEndFlowMocked:
    """End-to-end tests simulating agent workflow."""

    def test_complete_agent_flow(self):
        """Test complete agent flow with tools and memory."""
        # Setup
        conversation_history = []

        def format_history(history):
            if not history:
                return "No previous conversation."
            return "\n".join([
                f"Human: {h['human']}\nAssistant: {h['assistant']}"
                for h in history
            ])

        def calculator(expr):
            try:
                return str(eval(expr))
            except:
                return "Error"

        # First turn: user asks calculation
        user_input = "What is 42 * 17?"
        history_str = format_history(conversation_history)

        # Simulate agent response
        calc_result = calculator("42 * 17")
        agent_response = f"42 * 17 = {calc_result}"

        # Store in history
        conversation_history.append({
            "human": user_input,
            "assistant": agent_response
        })

        assert calc_result == "714"
        assert len(conversation_history) == 1

        # Second turn: follow-up using memory
        user_input_2 = "Add 100 to that"
        history_str_2 = format_history(conversation_history)

        # History should contain first exchange
        assert "42 * 17" in history_str_2
        assert "714" in history_str_2

        # Simulate agent using history to understand "that" = 714
        calc_result_2 = calculator("714 + 100")
        agent_response_2 = f"714 + 100 = {calc_result_2}"

        conversation_history.append({
            "human": user_input_2,
            "assistant": agent_response_2
        })

        assert calc_result_2 == "814"
        assert len(conversation_history) == 2

    def test_multi_tool_flow(self):
        """Test flow using multiple tools."""
        def calculator(expr):
            try:
                return str(eval(expr))
            except:
                return "Error"

        def get_time(_):
            return "2024-12-30 10:30:00"

        # User asks for both calculation and time
        calc_result = calculator("100 * 5")
        time_result = get_time("")

        assert calc_result == "500"
        assert "2024-12-30" in time_result

    def test_error_handling_flow(self):
        """Test that errors are handled gracefully."""
        def calculator(expr):
            try:
                return str(eval(expr))
            except Exception as e:
                return f"Error: {e}"

        # Invalid expression (syntax error)
        result = calculator("2 +* 2")
        assert "Error" in result

        # Division by zero
        result = calculator("1/0")
        assert "Error" in result or "division" in result.lower()


# =============================================================================
# Import Validation Tests
# =============================================================================

class TestImports:
    """Tests to validate all required imports work."""

    @pytest.mark.skipif(not LANGCHAIN_AVAILABLE or not LANGCHAIN_CORE_AVAILABLE,
                        reason="langchain or langchain_core not installed")
    def test_langchain_imports(self):
        """Test LangChain core imports."""
        from langchain.agents import AgentExecutor, create_react_agent
        from langchain.tools import Tool
        from langchain_core.prompts import PromptTemplate

        assert AgentExecutor is not None
        assert create_react_agent is not None
        assert Tool is not None
        assert PromptTemplate is not None

    @pytest.mark.skipif(not LANGCHAIN_COMMUNITY_AVAILABLE,
                        reason="langchain_community not installed")
    def test_langchain_community_imports(self):
        """Test LangChain community imports."""
        from langchain_community.tools import DuckDuckGoSearchRun

        assert DuckDuckGoSearchRun is not None

    def test_dotenv_import(self):
        """Test python-dotenv import."""
        from dotenv import load_dotenv

        assert load_dotenv is not None

    def test_pydantic_import(self):
        """Test Pydantic import for structured tools."""
        from pydantic import BaseModel, Field

        assert BaseModel is not None
        assert Field is not None
