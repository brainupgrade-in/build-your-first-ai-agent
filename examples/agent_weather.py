#!/usr/bin/env python3
"""
Build Your First AI Agent - Challenge 1: Weather Tool
======================================================
Add a weather tool using OpenWeatherMap's free API.

Prerequisites:
    1. Sign up at https://openweathermap.org/api
    2. Get your free API key
    3. Add to .env: OPENWEATHERMAP_API_KEY=your-key-here
    4. pip install requests

Video: https://www.youtube.com/@gheware-devops-ai
GitHub: https://github.com/brainupgrade-in/build-your-first-ai-agent
"""

import os
import requests
from datetime import datetime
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
# Weather Tool (NEW!)
# =============================================================================

def get_weather(city: str) -> str:
    """
    Get current weather for a city using OpenWeatherMap API.

    Args:
        city: City name (e.g., "London" or "Mumbai, IN")

    Returns:
        Weather information as a formatted string
    """
    api_key = os.getenv("OPENWEATHERMAP_API_KEY")

    if not api_key:
        return "Error: OPENWEATHERMAP_API_KEY not found in .env file"

    try:
        url = "https://api.openweathermap.org/data/2.5/weather"
        params = {
            "q": city,
            "appid": api_key,
            "units": "metric"  # Use Celsius
        }

        response = requests.get(url, params=params, timeout=10)
        data = response.json()

        if response.status_code != 200:
            return f"Error: {data.get('message', 'Unknown error')}"

        # Extract weather info
        temp = data["main"]["temp"]
        feels_like = data["main"]["feels_like"]
        humidity = data["main"]["humidity"]
        description = data["weather"][0]["description"]
        city_name = data["name"]
        country = data["sys"]["country"]

        return (
            f"Weather in {city_name}, {country}:\n"
            f"  Temperature: {temp}°C (feels like {feels_like}°C)\n"
            f"  Humidity: {humidity}%\n"
            f"  Conditions: {description.title()}"
        )

    except requests.exceptions.Timeout:
        return "Error: Request timed out"
    except Exception as e:
        return f"Error getting weather: {e}"

weather_tool = Tool(
    name="Weather",
    func=get_weather,
    description=(
        "Get current weather for a city. "
        "Input should be a city name like 'London' or 'Mumbai, IN'. "
        "Returns temperature, humidity, and conditions."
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

tools = [calculator_tool, time_tool, weather_tool]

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

print("Weather Agent ready!")
print("=" * 60)

def format_history(history: list) -> str:
    """Format conversation history for the prompt."""
    if not history:
        return "No previous conversation."
    return "\n".join([f"Human: {h['human']}\nAssistant: {h['assistant']}" for h in history])

if __name__ == "__main__":
    print("\nAI Agent with Weather Tool")
    print("Try: 'What's the weather in Tokyo?' or 'Is it warmer in Delhi or London?'")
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
