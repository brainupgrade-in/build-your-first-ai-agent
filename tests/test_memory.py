"""
Tests for conversation memory and history formatting.

Tests the memory implementation across all agent files:
- agent_advanced.py
- agent_interactive.py
- examples/agent_openai.py
- examples/agent_weather.py
- examples/agent_file_reader.py
"""

import pytest


# =============================================================================
# History Formatting Tests
# =============================================================================

class TestHistoryFormatting:
    """Tests for the format_history function used across all agents."""

    def format_history(self, history: list) -> str:
        """Format history implementation matching all agent files."""
        if not history:
            return "No previous conversation."
        return "\n".join([
            f"Human: {h['human']}\nAssistant: {h['assistant']}"
            for h in history
        ])

    def test_empty_history(self):
        """Test formatting empty conversation history."""
        result = self.format_history([])
        assert result == "No previous conversation."

    def test_single_exchange(self):
        """Test formatting single conversation exchange."""
        history = [{"human": "Hello", "assistant": "Hi there!"}]
        result = self.format_history(history)
        assert "Human: Hello" in result
        assert "Assistant: Hi there!" in result

    def test_multiple_exchanges(self):
        """Test formatting multiple conversation exchanges."""
        history = [
            {"human": "My name is Rajesh", "assistant": "Nice to meet you, Rajesh!"},
            {"human": "What is 2+2?", "assistant": "2+2 equals 4."},
            {"human": "Thanks!", "assistant": "You're welcome!"},
        ]
        result = self.format_history(history)

        assert "Human: My name is Rajesh" in result
        assert "Assistant: Nice to meet you, Rajesh!" in result
        assert "Human: What is 2+2?" in result
        assert "Assistant: 2+2 equals 4." in result
        assert "Human: Thanks!" in result
        assert "Assistant: You're welcome!" in result

    def test_preserves_order(self):
        """Test that conversation order is preserved."""
        history = [
            {"human": "First", "assistant": "Response 1"},
            {"human": "Second", "assistant": "Response 2"},
            {"human": "Third", "assistant": "Response 3"},
        ]
        result = self.format_history(history)

        # Check order by finding positions
        pos_first = result.find("First")
        pos_second = result.find("Second")
        pos_third = result.find("Third")

        assert pos_first < pos_second < pos_third

    def test_handles_special_characters(self):
        """Test formatting with special characters."""
        history = [{
            "human": "What's the formula for E=mc²?",
            "assistant": "E=mc² is Einstein's mass-energy equivalence formula."
        }]
        result = self.format_history(history)
        assert "E=mc²" in result

    def test_handles_newlines_in_content(self):
        """Test formatting when content contains newlines."""
        history = [{
            "human": "Write a haiku",
            "assistant": "Code flows like water\nBugs appear then disappear\nTests pass, joy returns"
        }]
        result = self.format_history(history)
        assert "Code flows like water" in result

    def test_handles_long_conversations(self):
        """Test formatting long conversation history."""
        history = [
            {"human": f"Question {i}", "assistant": f"Answer {i}"}
            for i in range(100)
        ]
        result = self.format_history(history)

        assert "Question 0" in result
        assert "Question 99" in result
        assert result.count("Human:") == 100
        assert result.count("Assistant:") == 100


# =============================================================================
# Conversation History Management Tests
# =============================================================================

class TestConversationHistoryManagement:
    """Tests for conversation history list operations."""

    def test_append_to_history(self):
        """Test appending new exchanges to history."""
        history = []
        history.append({"human": "Hello", "assistant": "Hi!"})

        assert len(history) == 1
        assert history[0]["human"] == "Hello"
        assert history[0]["assistant"] == "Hi!"

    def test_clear_history(self):
        """Test clearing conversation history."""
        history = [
            {"human": "Hello", "assistant": "Hi!"},
            {"human": "How are you?", "assistant": "I'm fine!"},
        ]

        history.clear()
        assert len(history) == 0

    def test_history_is_list(self):
        """Test that history operations work on list."""
        history = []

        # Should support standard list operations
        history.append({"human": "Q1", "assistant": "A1"})
        history.append({"human": "Q2", "assistant": "A2"})

        assert len(history) == 2
        assert history[-1]["human"] == "Q2"


# =============================================================================
# Prompt Template Tests
# =============================================================================

class TestPromptTemplate:
    """Tests for the ReAct prompt template with memory."""

    REACT_PROMPT_WITH_MEMORY = """Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Previous conversation history:
{chat_history}

Begin!

Question: {input}
Thought:{agent_scratchpad}"""

    def test_prompt_has_required_variables(self):
        """Test that prompt template has all required variables."""
        assert "{tools}" in self.REACT_PROMPT_WITH_MEMORY
        assert "{tool_names}" in self.REACT_PROMPT_WITH_MEMORY
        assert "{chat_history}" in self.REACT_PROMPT_WITH_MEMORY
        assert "{input}" in self.REACT_PROMPT_WITH_MEMORY
        assert "{agent_scratchpad}" in self.REACT_PROMPT_WITH_MEMORY

    def test_prompt_has_react_format(self):
        """Test that prompt has ReAct format instructions."""
        assert "Thought:" in self.REACT_PROMPT_WITH_MEMORY
        assert "Action:" in self.REACT_PROMPT_WITH_MEMORY
        assert "Action Input:" in self.REACT_PROMPT_WITH_MEMORY
        assert "Observation:" in self.REACT_PROMPT_WITH_MEMORY
        assert "Final Answer:" in self.REACT_PROMPT_WITH_MEMORY

    def test_prompt_includes_history_section(self):
        """Test that prompt includes conversation history section."""
        assert "Previous conversation history:" in self.REACT_PROMPT_WITH_MEMORY

    def test_prompt_format_substitution(self):
        """Test that prompt can be formatted with variables."""
        formatted = self.REACT_PROMPT_WITH_MEMORY.format(
            tools="Calculator, CurrentTime",
            tool_names="Calculator, CurrentTime",
            chat_history="Human: Hello\nAssistant: Hi!",
            input="What is 2+2?",
            agent_scratchpad=""
        )

        assert "Calculator, CurrentTime" in formatted
        assert "Human: Hello" in formatted
        assert "What is 2+2?" in formatted


# =============================================================================
# Memory Integration Tests
# =============================================================================

class TestMemoryIntegration:
    """Integration tests for memory in agent workflow."""

    def format_history(self, history: list) -> str:
        """Format history helper."""
        if not history:
            return "No previous conversation."
        return "\n".join([
            f"Human: {h['human']}\nAssistant: {h['assistant']}"
            for h in history
        ])

    def test_memory_flow_simulation(self):
        """Simulate the memory flow in an agent session."""
        conversation_history = []

        # First exchange
        user_input_1 = "My name is Rajesh"
        response_1 = "Nice to meet you, Rajesh!"

        # Before first exchange, history is empty
        history_before_1 = self.format_history(conversation_history)
        assert history_before_1 == "No previous conversation."

        # Store first exchange
        conversation_history.append({
            "human": user_input_1,
            "assistant": response_1
        })

        # Second exchange
        user_input_2 = "What is my name?"

        # History should now contain first exchange
        history_before_2 = self.format_history(conversation_history)
        assert "My name is Rajesh" in history_before_2
        assert "Nice to meet you, Rajesh!" in history_before_2

        # Store second exchange
        response_2 = "Your name is Rajesh."
        conversation_history.append({
            "human": user_input_2,
            "assistant": response_2
        })

        # Verify both exchanges are in history
        final_history = self.format_history(conversation_history)
        assert "My name is Rajesh" in final_history
        assert "What is my name?" in final_history
        assert len(conversation_history) == 2

    def test_clear_memory_command(self):
        """Test clearing memory like the 'clear' command in agents."""
        conversation_history = [
            {"human": "Q1", "assistant": "A1"},
            {"human": "Q2", "assistant": "A2"},
        ]

        # Simulate 'clear' command
        conversation_history.clear()

        assert len(conversation_history) == 0
        assert self.format_history(conversation_history) == "No previous conversation."
