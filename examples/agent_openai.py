#!/usr/bin/env python3
"""
Build Your First AI Agent - Using OpenAI (GPT-4) Instead of Claude
===================================================================
Same agent functionality but using OpenAI's GPT-4 model.

Prerequisites:
    pip install langchain-openai openai

Video: https://www.youtube.com/@gheware-devops-ai
GitHub: https://github.com/brainupgrade-in/build-your-first-ai-agent
"""

import os
from datetime import datetime
from dotenv import load_dotenv

# Use OpenAI instead of Anthropic
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_core.prompts import PromptTemplate
from langchain_community.tools import DuckDuckGoSearchRun

load_dotenv()

# =============================================================================
# The only change: Use ChatOpenAI instead of ChatAnthropic
# =============================================================================

llm = ChatOpenAI(
    model="gpt-4",  # or "gpt-4-turbo" or "gpt-3.5-turbo"
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY")
)

print("Brain initialized: GPT-4")

# =============================================================================
# ReAct Prompt with Memory Support
# =============================================================================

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

# =============================================================================
# Tools and Agent Setup
# =============================================================================

def calculator(expression: str) -> str:
    try:
        # Note: eval() is used here for simplicity in this educational example.
        return str(eval(expression))
    except Exception as e:
        return f"Error: {e}"

def get_current_time(query: str = "") -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

tools = [
    Tool(
        name="Calculator",
        func=calculator,
        description="For math calculations. Input: math expression."
    ),
    Tool(
        name="CurrentTime",
        func=get_current_time,
        description="Get current date and time."
    ),
    Tool(
        name="WebSearch",
        func=DuckDuckGoSearchRun().run,
        description="Search the internet for current information."
    )
]

# Conversation history for memory
conversation_history = []

prompt = PromptTemplate.from_template(REACT_PROMPT_WITH_MEMORY)
agent = create_react_agent(llm, tools, prompt)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True
)

print("OpenAI Agent ready!")
print("=" * 60)

def format_history(history: list) -> str:
    """Format conversation history for the prompt."""
    if not history:
        return "No previous conversation."
    return "\n".join([f"Human: {h['human']}\nAssistant: {h['assistant']}" for h in history])

if __name__ == "__main__":
    print("\nOpenAI GPT-4 Agent with Web Search and Memory")
    print("Type 'quit' to exit, 'clear' to reset memory.\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break

        if user_input.lower() == 'clear':
            conversation_history.clear()
            print("Memory cleared!\n")
            continue

        if not user_input:
            continue

        try:
            response = agent_executor.invoke({
                "input": user_input,
                "chat_history": format_history(conversation_history)
            })

            # Store in memory
            conversation_history.append({
                "human": user_input,
                "assistant": response['output']
            })

            print(f"\nAgent: {response['output']}\n")
        except Exception as e:
            print(f"\nError: {e}\n")
