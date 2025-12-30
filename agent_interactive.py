#!/usr/bin/env python3
"""
Build Your First AI Agent - Bonus: Interactive Chat Agent
==========================================================
A polished interactive chat experience with the advanced agent.

Video: https://www.youtube.com/@gheware-devops-ai
GitHub: https://github.com/brainupgrade-in/build-your-first-ai-agent

Usage:
    python agent_interactive.py
"""

import os
import sys
from datetime import datetime
from dotenv import load_dotenv

from langchain_anthropic import ChatAnthropic
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_core.prompts import PromptTemplate
from langchain_community.tools import DuckDuckGoSearchRun

# Load environment variables
load_dotenv()

# ReAct prompt template with memory support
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

def clear_screen():
    """Clear the terminal screen."""
    os.system('cls' if os.name == 'nt' else 'clear')

def print_banner():
    """Print welcome banner."""
    banner = """
    ╔═══════════════════════════════════════════════════════════╗
    ║                                                           ║
    ║         BUILD YOUR FIRST AI AGENT                        ║
    ║         Interactive Chat Mode                             ║
    ║                                                           ║
    ║         Gheware DevOps AI                                 ║
    ║         github.com/brainupgrade-in                        ║
    ║                                                           ║
    ╚═══════════════════════════════════════════════════════════╝
    """
    print(banner)

def create_agent():
    """Create and return the AI agent."""

    # Check API key
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("\n Error: ANTHROPIC_API_KEY not found!")
        print("   Please create a .env file with your API key.")
        print("   See .env.example for the format.\n")
        sys.exit(1)

    # Create LLM
    llm = ChatAnthropic(
        model="claude-sonnet-4-20250514",
        temperature=0,
        api_key=api_key
    )

    # Create tools
    def calculator(expression: str) -> str:
        try:
            # Note: eval() is used here for simplicity in this educational example.
            # For production code, use a safer alternative like numexpr or ast.literal_eval
            return str(eval(expression))
        except Exception as e:
            return f"Error: {e}"

    def get_current_time(query: str = "") -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    tools = [
        Tool(
            name="Calculator",
            func=calculator,
            description="For math calculations. Input: math expression like '2+2'"
        ),
        Tool(
            name="CurrentTime",
            func=get_current_time,
            description="Get current date and time. No input needed."
        ),
        Tool(
            name="WebSearch",
            func=DuckDuckGoSearchRun().run,
            description="Search the internet. Input: search query"
        )
    ]

    # Assemble agent with memory-aware prompt
    prompt = PromptTemplate.from_template(REACT_PROMPT_WITH_MEMORY)
    agent = create_react_agent(llm, tools, prompt)

    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=False,  # Clean output for interactive mode
        handle_parsing_errors=True
    )

def format_history(history: list) -> str:
    """Format conversation history for the prompt."""
    if not history:
        return "No previous conversation."
    return "\n".join([f"Human: {h['human']}\nAssistant: {h['assistant']}" for h in history])

def main():
    """Main interactive loop."""
    clear_screen()
    print_banner()

    print(" Initializing agent...")
    agent = create_agent()
    print(" Agent ready!\n")

    print(" Commands:")
    print("   'quit' or 'exit' - Exit the chat")
    print("   'clear' - Clear screen (keeps memory)")
    print("   'reset' - Clear screen and memory")
    print("   'verbose' - Toggle detailed output")
    print("   'help' - Show example queries\n")

    verbose_mode = False
    conversation_history = []  # Memory storage

    while True:
        try:
            user_input = input(" You: ").strip()

            if not user_input:
                continue

            # Handle commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\n Goodbye! Keep building amazing AI agents!")
                print(" Subscribe: youtube.com/@gheware-devops-ai\n")
                break

            if user_input.lower() == 'clear':
                clear_screen()
                print_banner()
                continue

            if user_input.lower() == 'reset':
                clear_screen()
                print_banner()
                conversation_history.clear()
                print(" Memory cleared!\n")
                continue

            if user_input.lower() == 'verbose':
                verbose_mode = not verbose_mode
                agent.verbose = verbose_mode
                status = "ON" if verbose_mode else "OFF"
                print(f" Verbose mode: {status}\n")
                continue

            if user_input.lower() == 'help':
                print("\n Example queries:")
                print("   - What is 42 * 17 + 100?")
                print("   - What time is it?")
                print("   - Search for the population of India")
                print("   - My name is Rajesh (then ask: What's my name?)")
                print("   - What's 10% of India's population?\n")
                continue

            # Run the agent with conversation history
            print("\n Thinking...\n")
            response = agent.invoke({
                "input": user_input,
                "chat_history": format_history(conversation_history)
            })

            # Store in memory
            conversation_history.append({
                "human": user_input,
                "assistant": response['output']
            })

            print(f" Agent: {response['output']}\n")

        except KeyboardInterrupt:
            print("\n\n Interrupted. Type 'quit' to exit.\n")
        except Exception as e:
            print(f"\n Error: {e}\n")

if __name__ == "__main__":
    main()
