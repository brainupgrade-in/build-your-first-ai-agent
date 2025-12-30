# Build Your First AI Agent

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Tests](https://img.shields.io/badge/Tests-70%20total-brightgreen.svg)

> Complete code for the 4-part YouTube series by [Gheware DevOps AI](https://www.youtube.com/@gheware-devops-ai)
>
> **Watch the playlist:** [Build Your First AI Agent](https://www.youtube.com/playlist?list=PLqGvN2U9LT-uEffnRr4MW-eqeaX24OcmI)

Build a working AI agent from scratch in Python! This agent can:
- Do mathematical calculations
- Tell the current time
- Search the web for information (DuckDuckGo - free, no API key needed!)
- Remember your conversation context across multiple turns

## Key Features

| Feature | Description |
|---------|-------------|
| **ReAct Pattern** | Implements Reason-Act-Observe loop for intelligent tool use |
| **Working Memory** | Conversation history that persists across turns |
| **Multiple Tools** | Calculator, Time, Web Search, and custom tools |
| **LLM Flexibility** | Works with Claude (default) or OpenAI GPT-4 |
| **Comprehensive Tests** | 70 tests covering tools, memory, and integration |
| **Educational Code** | Well-commented, step-by-step implementation |

## Video Series

| Episode | Title | Duration |
|---------|-------|----------|
| 1 | What Are AI Agents? | ~8 min |
| 2 | Setting Up Your Environment | ~8 min |
| 3 | Building Your First Agent | ~8 min |
| 4 | Advanced Features (Search & Memory) | ~8 min |

[Watch the full playlist](https://www.youtube.com/playlist?list=PLqGvN2U9LT-uEffnRr4MW-eqeaX24OcmI)

## Quick Start

```bash
# Clone the repository
git clone https://github.com/brainupgrade-in/build-your-first-ai-agent.git
cd build-your-first-ai-agent

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up your API key
cp .env.example .env
# Edit .env and add your Anthropic API key

# Run the basic agent (Episode 3)
python agent_basic.py

# Run the advanced agent (Episode 4)
python agent_advanced.py

# Run the interactive chat agent
python agent_interactive.py
```

## Prerequisites

- Python 3.10 or higher
- Anthropic API key (get one at [console.anthropic.com](https://console.anthropic.com))

## Project Structure

```
build-your-first-ai-agent/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── .env.example             # API key template
├── .gitignore               # Git ignore rules
├── pytest.ini               # Test configuration
│
├── agent_basic.py           # Episode 3: Basic agent (calculator + time)
├── agent_advanced.py        # Episode 4: With web search + memory
├── agent_interactive.py     # Bonus: Interactive chat mode
│
├── examples/
│   ├── agent_openai.py      # Using OpenAI instead of Anthropic
│   ├── agent_weather.py     # Challenge: Weather tool
│   ├── agent_file_reader.py # Challenge: File reading tool
│   └── custom_tools.py      # How to create custom tools
│
└── tests/
    ├── conftest.py          # Pytest fixtures
    ├── test_tools.py        # Tool function tests
    ├── test_memory.py       # Memory/history tests
    └── test_integration.py  # Integration tests
```

## Episode Breakdown

### Episode 1: Understanding AI Agents (Concepts)

No code - learn the theory:
- Chatbots vs AI Agents
- The ReAct pattern (Reason → Act → Observe → Repeat)
- Three components: Brain (LLM), Tools, Memory

### Episode 2: Environment Setup

Setup steps:
1. Install Python 3.10+
2. Create project folder and virtual environment
3. Install packages: `pip install -r requirements.txt`
4. Get API key from [console.anthropic.com](https://console.anthropic.com)
5. Create `.env` file with your key

### Episode 3: Building the Basic Agent

**File:** `agent_basic.py`

Creates an agent with:
- Calculator tool (math operations)
- CurrentTime tool (date/time)

```python
# Example usage
python agent_basic.py
# Ask: "What is 42 * 17 + 100? Also what time is it?"
```

### Episode 4: Advanced Features

**File:** `agent_advanced.py`

Adds:
- Web search (DuckDuckGo - free, no API key needed!)
- Conversation memory that actually works!

```bash
# Example usage
python agent_advanced.py

# Try these queries in sequence:
# 1. "What is the population of Japan?"
# 2. "Calculate 5% of that"        # Agent remembers the population!
# 3. "My name is Rajesh"
# 4. "What's my name?"             # Agent remembers your name!

# Commands:
# - Type 'clear' to reset memory
# - Type 'quit' to exit
```

### Bonus: Interactive Chat Agent

**File:** `agent_interactive.py`

A polished chat experience with all features:

```bash
python agent_interactive.py
```

**Available Commands:**
| Command | Description |
|---------|-------------|
| `quit` / `exit` | Exit the chat |
| `clear` | Clear screen (keeps memory) |
| `reset` | Clear screen and memory |
| `verbose` | Toggle detailed agent output |
| `help` | Show example queries |

## API Key Setup

1. Go to [console.anthropic.com](https://console.anthropic.com)
2. Create a free account
3. Navigate to API Keys
4. Click "Create Key"
5. Copy the key immediately (shown only once!)
6. Create `.env` file:

```bash
cp .env.example .env
```

7. Edit `.env` and paste your key:

```
ANTHROPIC_API_KEY=sk-ant-your-key-here
```

## Using OpenAI Instead

If you prefer GPT-4 over Claude, see `examples/agent_openai.py`:

```python
pip install langchain-openai
```

Then use:
```python
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4", temperature=0)
```

## Challenges

After completing the series, try these challenges:

### Challenge 1: Weather Tool
Add a weather tool using OpenWeatherMap API.
See: `examples/agent_weather.py`

### Challenge 2: File Reader
Create a tool that reads and analyzes text files.
See: `examples/agent_file_reader.py`

### Challenge 3: Research Assistant
Combine search + file writing to create research reports.

### Challenge 4: Multi-Tool Queries
Ask complex questions requiring multiple tools:
- "What's the weather in Tokyo and convert 25°C to Fahrenheit?"
- "Search for Python's latest version and calculate days since release"

## Running Tests

The project includes a comprehensive test suite to verify all components work correctly.

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest tests/test_tools.py

# Run with coverage report
pytest --cov=. --cov-report=term-missing

# Run only unit tests (no langchain dependencies required)
pytest tests/test_tools.py tests/test_memory.py
```

### Test Categories

| Test File | Description | Dependencies |
|-----------|-------------|--------------|
| `test_tools.py` | Calculator, time, file reader, converter tests | None (standalone) |
| `test_memory.py` | Conversation history and memory tests | None (standalone) |
| `test_integration.py` | LangChain integration tests | langchain, langchain-community |

Tests that require optional dependencies are automatically skipped if those packages aren't installed.

## How Memory Works

The agent uses a custom ReAct prompt template with conversation history:

```
Previous conversation history:
Human: My name is Rajesh
Assistant: Nice to meet you, Rajesh!
Human: What is 100 * 5?
Assistant: 100 * 5 = 500

Question: What's my name and what was my last calculation?
```

This allows the agent to:
- Remember facts you've shared (names, preferences)
- Reference previous calculations
- Maintain context across multiple turns
- Build on previous search results

**Key Implementation:**
- History is stored as a simple Python list
- Each exchange is formatted as `Human: ... / Assistant: ...`
- The `{chat_history}` variable is injected into the ReAct prompt
- Memory persists until you type `clear` or restart the agent

## Troubleshooting

### "API key not found"
- Make sure `.env` file exists
- Check the key is correct (no extra spaces)
- Ensure `load_dotenv()` is called before using the key

### "Module not found"
- Activate virtual environment: `source venv/bin/activate`
- Install dependencies: `pip install -r requirements.txt`

### "Rate limit exceeded"
- Wait a few minutes and try again
- Check your API usage at console.anthropic.com

### Agent loops forever
- Check tool descriptions are clear and specific
- Reduce temperature to 0 for more predictable behavior

## Resources

### Documentation
- [LangChain Docs](https://docs.langchain.com)
- [Anthropic Docs](https://docs.anthropic.com)
- [LangChain Agents Guide](https://python.langchain.com/docs/concepts/agents)

### Related Videos
- [What is Agentic AI?](https://www.youtube.com/watch?v=8DkZEFl7WFI)
- [Claude Code vs Copilot vs Cursor](https://www.youtube.com/watch?v=EUmSTacO1Mo)

### Community
- Subscribe: [Gheware DevOps AI](https://www.youtube.com/@gheware-devops-ai)
- Website: [brainupgrade.in](https://brainupgrade.in)
- GitHub: [github.com/brainupgrade-in](https://github.com/brainupgrade-in)

## License

MIT License - feel free to use, modify, and share!

## Contributing

Found a bug or want to add a feature?
1. Fork the repository
2. Create a branch
3. Make your changes
4. Submit a pull request

---

Made with ❤️ by [Gheware DevOps AI](https://www.youtube.com/@gheware-devops-ai)

**Keep Building, Keep Learning!**
