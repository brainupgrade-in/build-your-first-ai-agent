#!/usr/bin/env python3
"""
Build Your First AI Agent - Challenge 2: File Reader Tool
==========================================================
Create a tool that reads and analyzes text files.

Video: https://www.youtube.com/@gheware-devops-ai
GitHub: https://github.com/brainupgrade-in/build-your-first-ai-agent
"""

import os
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

from langchain_anthropic import ChatAnthropic
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_core.prompts import PromptTemplate

load_dotenv()

# =============================================================================
# Create LLM
# =============================================================================

llm = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    temperature=0,
    api_key=os.getenv("ANTHROPIC_API_KEY")
)

# =============================================================================
# File Reader Tool (NEW!)
# =============================================================================

def read_file(file_path: str) -> str:
    """
    Read the contents of a text file.

    Args:
        file_path: Path to the file to read

    Returns:
        File contents or error message
    """
    try:
        path = Path(file_path.strip())

        if not path.exists():
            return f"Error: File not found: {file_path}"

        if not path.is_file():
            return f"Error: Not a file: {file_path}"

        # Check file size (limit to 100KB)
        size = path.stat().st_size
        if size > 100 * 1024:
            return f"Error: File too large ({size} bytes). Max 100KB."

        # Read file
        content = path.read_text(encoding='utf-8')

        # Return with metadata
        lines = len(content.splitlines())
        words = len(content.split())

        return (
            f"File: {path.name}\n"
            f"Lines: {lines}, Words: {words}, Size: {size} bytes\n"
            f"\n--- Content ---\n{content}"
        )

    except UnicodeDecodeError:
        return "Error: File is not a text file"
    except Exception as e:
        return f"Error reading file: {e}"

def list_files(directory: str) -> str:
    """
    List files in a directory.

    Args:
        directory: Path to directory (or '.' for current)

    Returns:
        List of files or error message
    """
    try:
        path = Path(directory.strip() if directory.strip() else '.')

        if not path.exists():
            return f"Error: Directory not found: {directory}"

        if not path.is_dir():
            return f"Error: Not a directory: {directory}"

        files = list(path.iterdir())

        if not files:
            return f"Directory is empty: {directory}"

        result = [f"Files in {path.absolute()}:\n"]
        for f in sorted(files):
            if f.is_file():
                size = f.stat().st_size
                result.append(f"  [FILE] {f.name} ({size} bytes)")
            else:
                result.append(f"  [DIR]  {f.name}/")

        return "\n".join(result)

    except Exception as e:
        return f"Error listing files: {e}"

file_reader_tool = Tool(
    name="ReadFile",
    func=read_file,
    description=(
        "Read the contents of a text file. "
        "Input should be a file path like 'readme.txt' or '/path/to/file.py'. "
        "Returns the file contents with line and word counts."
    )
)

list_files_tool = Tool(
    name="ListFiles",
    func=list_files,
    description=(
        "List files in a directory. "
        "Input should be a directory path like '.' or '/path/to/dir'. "
        "Returns a list of files and subdirectories."
    )
)

# =============================================================================
# Other Tools
# =============================================================================

def calculator(expression: str) -> str:
    try:
        # Note: eval() is used here for simplicity in this educational example.
        return str(eval(expression))
    except Exception as e:
        return f"Error: {e}"

def get_current_time(query: str = "") -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

calculator_tool = Tool(
    name="Calculator",
    func=calculator,
    description="For math calculations."
)

time_tool = Tool(
    name="CurrentTime",
    func=get_current_time,
    description="Get current date and time."
)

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
# Assemble Agent
# =============================================================================

tools = [calculator_tool, time_tool, file_reader_tool, list_files_tool]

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

print("File Reader Agent ready!")
print("=" * 60)

def format_history(history: list) -> str:
    """Format conversation history for the prompt."""
    if not history:
        return "No previous conversation."
    return "\n".join([f"Human: {h['human']}\nAssistant: {h['assistant']}" for h in history])

if __name__ == "__main__":
    print("\nAI Agent with File Reader Tool")
    print("Try:")
    print("  - 'List files in the current directory'")
    print("  - 'Read the README.md file'")
    print("  - 'How many lines are in requirements.txt?'")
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
