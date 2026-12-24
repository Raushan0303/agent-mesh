"""meshloop: an agent SDK where every run is an append-only event log.

from meshloop import Agent, tool

@tool
def get_price(item: str) -> float:
    \"\"\"Price of one unit of an item, in USD.\"\"\"
    return 4.0

agent = Agent("groq/llama-3.3-70b-versatile", tools=[get_price], budget_usd=0.05)
result = agent.run("What do 3 USB-C cables cost?")
print(result.answer, result.cost_usd, result.prefix_breaks)
"""

from .agent import Agent, Hooks
from .errors import (
    ConfigError,
    LogError,
    MeshloopError,
    ProviderError,
    ReplayError,
    RunBusyError,
)
from .events import (
    ApprovalDecided,
    ApprovalRequested,
    Event,
    ModelResponded,
    OutcomeRequested,
    Record,
    RunFinished,
    RunStarted,
    ToolFinished,
    ToolStarted,
)
from .journal import Journal, JsonlJournal, LeasingJournal, MemoryJournal
from .providers import OpenAICompatible, Provider
from .result import RunResult
from .tools import FunctionTool, Tool, Toolbox, ToolContext, tool
from .types import (
    AssistantMessage,
    Message,
    ModelRequest,
    ModelResponse,
    Price,
    StopReason,
    SystemMessage,
    ToolCall,
    ToolMessage,
    ToolSchema,
    Usage,
    UserMessage,
)

__version__ = "0.1.0.dev0"

__all__ = [
    "Agent",
    "ApprovalDecided",
    "ApprovalRequested",
    "AssistantMessage",
    "ConfigError",
    "Event",
    "FunctionTool",
    "Hooks",
    "Journal",
    "JsonlJournal",
    "LeasingJournal",
    "LogError",
    "MemoryJournal",
    "MeshloopError",
    "Message",
    "ModelRequest",
    "ModelResponded",
    "ModelResponse",
    "OpenAICompatible",
    "OutcomeRequested",
    "Price",
    "Provider",
    "ProviderError",
    "Record",
    "ReplayError",
    "RunBusyError",
    "RunFinished",
    "RunResult",
    "RunStarted",
    "StopReason",
    "SystemMessage",
    "Tool",
    "ToolCall",
    "ToolContext",
    "ToolFinished",
    "ToolMessage",
    "ToolSchema",
    "ToolStarted",
    "Toolbox",
    "Usage",
    "UserMessage",
    "tool",
]
