#!/usr/bin/env python3
"""
Build Your First AI Agent - How to Create Custom Tools
========================================================
Learn the anatomy of a LangChain Tool and create your own.

Video: https://www.youtube.com/@gheware-devops-ai
GitHub: https://github.com/brainupgrade-in/build-your-first-ai-agent
"""

from langchain.tools import Tool, StructuredTool
from pydantic import BaseModel, Field

# =============================================================================
# ANATOMY OF A TOOL
# =============================================================================
#
# Every tool has THREE components:
#
# 1. NAME - What the agent calls it (no spaces, PascalCase preferred)
# 2. FUNCTION - The Python function that does the work
# 3. DESCRIPTION - Tells the agent WHEN to use this tool (CRITICAL!)
#
# The description is the most important part! A bad description means
# the agent won't know when to use your tool.
#
# =============================================================================


# =============================================================================
# METHOD 1: Simple Tool (for basic functions)
# =============================================================================

def greet_user(name: str) -> str:
    """Greet a user by name."""
    return f"Hello, {name}! Welcome to AI agents!"

# Wrap the function as a Tool
greeting_tool = Tool(
    name="Greeter",
    func=greet_user,
    description=(
        "Greet a user by name. "
        "Use this when someone introduces themselves or asks for a greeting. "
        "Input: The person's name (e.g., 'Rajesh')"
    )
)


# =============================================================================
# METHOD 2: Tool with Default Parameter
# =============================================================================

def get_joke(topic: str = "programming") -> str:
    """Get a joke about a topic."""
    jokes = {
        "programming": "Why do programmers prefer dark mode? Because light attracts bugs!",
        "python": "I would tell you a UDP joke, but you might not get it.",
        "ai": "Why did the neural network go to therapy? Too many deep issues!",
        "docker": "A container walks into a bar... and everything is portable!",
    }
    topic = topic.lower().strip()
    return jokes.get(topic, f"Sorry, no joke about '{topic}'. Try: programming, python, ai, docker")

joke_tool = Tool(
    name="TellJoke",
    func=get_joke,
    description=(
        "Tell a tech joke. "
        "Use this when user wants humor or a joke. "
        "Input: Topic like 'programming', 'python', 'ai', or 'docker'"
    )
)


# =============================================================================
# METHOD 3: StructuredTool (for multiple parameters)
# =============================================================================

# Define input schema with Pydantic
class ConversionInput(BaseModel):
    value: float = Field(description="The number to convert")
    from_unit: str = Field(description="Original unit (celsius, fahrenheit, km, miles)")
    to_unit: str = Field(description="Target unit (celsius, fahrenheit, km, miles)")

def unit_converter(value: float, from_unit: str, to_unit: str) -> str:
    """Convert between units."""
    from_unit = from_unit.lower().strip()
    to_unit = to_unit.lower().strip()

    # Temperature conversions
    if from_unit == "celsius" and to_unit == "fahrenheit":
        result = (value * 9/5) + 32
        return f"{value}°C = {result:.2f}°F"
    elif from_unit == "fahrenheit" and to_unit == "celsius":
        result = (value - 32) * 5/9
        return f"{value}°F = {result:.2f}°C"

    # Distance conversions
    elif from_unit == "km" and to_unit == "miles":
        result = value * 0.621371
        return f"{value} km = {result:.2f} miles"
    elif from_unit == "miles" and to_unit == "km":
        result = value * 1.60934
        return f"{value} miles = {result:.2f} km"

    else:
        return f"Cannot convert from {from_unit} to {to_unit}"

conversion_tool = StructuredTool.from_function(
    func=unit_converter,
    name="UnitConverter",
    description=(
        "Convert between units. "
        "Supports: celsius/fahrenheit (temperature), km/miles (distance). "
        "Provide value, from_unit, and to_unit."
    ),
    args_schema=ConversionInput
)


# =============================================================================
# METHOD 4: Tool with Error Handling
# =============================================================================

def safe_divide(expression: str) -> str:
    """
    Safely divide two numbers.
    Input format: 'numerator / denominator' like '10 / 2'
    """
    try:
        parts = expression.split('/')
        if len(parts) != 2:
            return "Error: Use format 'numerator / denominator' like '10 / 2'"

        numerator = float(parts[0].strip())
        denominator = float(parts[1].strip())

        if denominator == 0:
            return "Error: Cannot divide by zero!"

        result = numerator / denominator
        return f"{numerator} / {denominator} = {result:.4f}"

    except ValueError:
        return "Error: Both values must be numbers"
    except Exception as e:
        return f"Error: {e}"

division_tool = Tool(
    name="SafeDivide",
    func=safe_divide,
    description=(
        "Safely divide two numbers with error handling. "
        "Input format: 'numerator / denominator' like '100 / 4'. "
        "Handles division by zero gracefully."
    )
)


# =============================================================================
# METHOD 5: Tool that Calls an API (Template)
# =============================================================================

def api_template(query: str) -> str:
    """
    Template for a tool that calls an external API.
    Replace this with your actual API logic.
    """
    import os
    # import requests  # Uncomment if using

    api_key = os.getenv("YOUR_API_KEY")
    if not api_key:
        return "Error: YOUR_API_KEY not found in environment"

    # Example API call structure:
    # url = "https://api.example.com/endpoint"
    # headers = {"Authorization": f"Bearer {api_key}"}
    # params = {"query": query}
    # response = requests.get(url, headers=headers, params=params)
    # return response.json()["result"]

    return f"API template for query: {query}"

# api_tool = Tool(
#     name="ExternalAPI",
#     func=api_template,
#     description="Call an external API. Input: your query."
# )


# =============================================================================
# BEST PRACTICES FOR TOOL DESCRIPTIONS
# =============================================================================
#
# GOOD Description:
# "Calculate mathematical expressions. Input should be a valid Python math
#  expression like '2 + 2', '100 * 5 / 2', or 'pow(2, 10)'. Returns the result."
#
# BAD Description:
# "Does math"  (Too vague - agent won't know when to use it)
#
# GOOD Description:
# "Search the internet for current information. Use this for facts, news,
#  or anything you don't know. Input: search query like 'population of India'"
#
# BAD Description:
# "Web search"  (Doesn't explain WHEN to use it)
#
# Tips:
# 1. Be specific about what the tool does
# 2. Explain when the agent should use it
# 3. Give example inputs
# 4. Mention any limitations
#
# =============================================================================


# =============================================================================
# DEMO: Use the custom tools
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Custom Tools Demo")
    print("=" * 60)

    # Test greeting tool
    print("\n1. Greeting Tool:")
    print(f"   Input: 'Rajesh'")
    print(f"   Output: {greeting_tool.run('Rajesh')}")

    # Test joke tool
    print("\n2. Joke Tool:")
    print(f"   Input: 'python'")
    print(f"   Output: {joke_tool.run('python')}")

    # Test conversion tool
    print("\n3. Conversion Tool:")
    print(f"   Input: value=25, from_unit='celsius', to_unit='fahrenheit'")
    print(f"   Output: {conversion_tool.run({'value': 25, 'from_unit': 'celsius', 'to_unit': 'fahrenheit'})}")

    # Test division tool
    print("\n4. Safe Division Tool:")
    print(f"   Input: '100 / 0'")
    print(f"   Output: {division_tool.run('100 / 0')}")

    print("\n" + "=" * 60)
    print("Now add these tools to your agent!")
    print("See agent_basic.py for how to integrate them.")
    print("=" * 60)
