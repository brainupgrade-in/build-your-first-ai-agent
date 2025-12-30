#!/usr/bin/env python3
"""
Build Your First AI Agent - Episode 3: Basic Agent
====================================================
This agent has two tools: Calculator and CurrentTime.

Video: https://www.youtube.com/@gheware-devops-ai
GitHub: https://github.com/brainupgrade-in/build-your-first-ai-agent

Usage:
    python agent_basic.py
"""

import os
from datetime import datetime
from dotenv import load_dotenv

from langchain_anthropic import ChatAnthropic
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain import hub

# Load environment variables from .env file
load_dotenv()

# =============================================================================
# STEP 1: Create the Brain (LLM)
# =============================================================================

llm = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    temperature=0,  # 0 = consistent responses, higher = more creative
    api_key=os.getenv("ANTHROPIC_API_KEY")
)

print("Brain initialized: Claude Sonnet")

# =============================================================================
# STEP 2: Create Tools (The Hands)
# =============================================================================

# Tool 1: Calculator
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression.

    Args:
        expression: A math expression like "2 + 2" or "100 * 5"

    Returns:
        The result as a string
    """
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
    """
    Get the current date and time.

    Args:
        query: Not used, but required by LangChain

    Returns:
        Current date and time as a formatted string
    """
    now = datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S")

time_tool = Tool(
    name="CurrentTime",
    func=get_current_time,
    description="Get the current date and time. No input required."
)

print("Tools created: Calculator, CurrentTime")

# =============================================================================
# STEP 3: Assemble the Agent
# =============================================================================

# Collect all tools
tools = [calculator_tool, time_tool]

# Get the ReAct prompt template from LangChain Hub
prompt = hub.pull("hwchase17/react")

# Create the agent with the brain, tools, and prompt
agent = create_react_agent(llm, tools, prompt)

# Create the executor that runs everything
# verbose=True shows the thinking process (great for learning!)
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True
)

print("Agent assembled and ready!")
print("=" * 60)

# =============================================================================
# STEP 4: Test the Agent
# =============================================================================

if __name__ == "__main__":
    # Test query that uses both tools
    test_query = "What is 42 times 17 plus 100? Also, what time is it?"

    print(f"\nQuestion: {test_query}\n")
    print("-" * 60)

    # Run the agent
    response = agent_executor.invoke({"input": test_query})

    print("-" * 60)
    print(f"\nFinal Answer: {response['output']}")
    print("=" * 60)

    # Interactive mode (optional)
    print("\n Want to ask more questions? Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Goodbye! Keep building AI agents!")
            break

        if not user_input:
            continue

        try:
            response = agent_executor.invoke({"input": user_input})
            print(f"\nAgent: {response['output']}\n")
        except Exception as e:
            print(f"\nError: {e}\n")
