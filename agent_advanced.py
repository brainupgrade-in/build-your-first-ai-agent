#!/usr/bin/env python3
"""
Build Your First AI Agent - Episode 4: Advanced Agent
======================================================
This agent has four tools: Calculator, CurrentTime, WebSearch, and Memory.

Video: https://www.youtube.com/@gheware-devops-ai
GitHub: https://github.com/brainupgrade-in/build-your-first-ai-agent

Usage:
    python agent_advanced.py
"""

import os
from datetime import datetime
from dotenv import load_dotenv

from langchain_anthropic import ChatAnthropic
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_core.prompts import PromptTemplate
from langchain_community.tools import DuckDuckGoSearchRun

# Load environment variables from .env file
load_dotenv()

# =============================================================================
# STEP 1: Create the Brain (LLM)
# =============================================================================

llm = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    temperature=0,
    api_key=os.getenv("ANTHROPIC_API_KEY")
)

print("Brain initialized: Claude Sonnet")

# =============================================================================
# STEP 2: Create Tools (The Hands)
# =============================================================================

# Tool 1: Calculator
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression."""
    try:
        # Note: eval() is used here for simplicity in this educational example.
        # For production code, use a safer alternative like numexpr or ast.literal_eval
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Error calculating: {e}"

calculator_tool = Tool(
    name="Calculator",
    func=calculator,
    description="Useful for mathematical calculations. Input should be a valid math expression like '2 + 2' or '100 * 5 / 2'."
)

# Tool 2: Current Time
def get_current_time(query: str = "") -> str:
    """Get the current date and time."""
    now = datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S")

time_tool = Tool(
    name="CurrentTime",
    func=get_current_time,
    description="Get the current date and time. No input required."
)

# Tool 3: Web Search (NEW!)
# DuckDuckGo is free and doesn't require an API key
search = DuckDuckGoSearchRun()

search_tool = Tool(
    name="WebSearch",
    func=search.run,
    description="Search the internet for current information. Use this for facts, news, or information you don't know. Input should be a search query."
)

print("Tools created: Calculator, CurrentTime, WebSearch")

# =============================================================================
# STEP 3: Create Memory (NEW!)
# =============================================================================

# Simple in-memory conversation history
# This list stores the conversation so the agent can reference previous exchanges
conversation_history = []

print("Memory initialized: Conversation history list")

# =============================================================================
# STEP 4: Create ReAct Prompt with Memory Support
# =============================================================================

# Custom ReAct prompt that includes conversation history
# The {chat_history} variable is crucial for memory to work!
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

prompt = PromptTemplate.from_template(REACT_PROMPT_WITH_MEMORY)

# =============================================================================
# STEP 5: Assemble the Agent
# =============================================================================

# Collect all tools
tools = [calculator_tool, time_tool, search_tool]

# Create the agent
agent = create_react_agent(llm, tools, prompt)

# Create the executor
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True
)

print("Advanced agent assembled and ready!")
print("=" * 60)

# =============================================================================
# STEP 6: Test the Agent
# =============================================================================

def format_history(history: list) -> str:
    """Format conversation history for the prompt."""
    if not history:
        return "No previous conversation."
    return "\n".join([f"Human: {h['human']}\nAssistant: {h['assistant']}" for h in history])

if __name__ == "__main__":
    print("\nAdvanced AI Agent with Web Search and Memory")
    print("=" * 60)
    print("Try these example queries:")
    print("  1. 'What is the population of Japan?'")
    print("  2. 'Calculate 5% of that' (tests memory)")
    print("  3. 'My name is Rajesh'")
    print("  4. 'What's my name?' (tests memory)")
    print("  5. 'Search for the latest Python version'")
    print("\nType 'quit' to exit, 'clear' to reset memory.\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\nGoodbye! Keep building AI agents!")
            break

        if user_input.lower() == 'clear':
            conversation_history.clear()
            print("Memory cleared!\n")
            continue

        if not user_input:
            continue

        try:
            print("-" * 60)
            # Pass the formatted conversation history to the agent
            response = agent_executor.invoke({
                "input": user_input,
                "chat_history": format_history(conversation_history)
            })
            print("-" * 60)

            # Store this exchange in memory
            conversation_history.append({
                "human": user_input,
                "assistant": response['output']
            })

            print(f"\nAgent: {response['output']}\n")
        except Exception as e:
            print(f"\nError: {e}\n")
