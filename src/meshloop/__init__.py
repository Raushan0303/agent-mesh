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
    StorageError,
)
from .events import (
    ApprovalDecided,
    ApprovalRequested,
    CancelRequested,
    Event,
    ModelFailed,
    ModelRequested,
    ModelResponded,
    OutcomeRequested,
    Record,
    RunFinished,
    RunStarted,
    ToolErrorKind,
    ToolFinished,
    ToolStarted,
)
from .journal import Journal, JsonlJournal, LeasingJournal, MemoryJournal
from .providers import OpenAICompatible, Provider, StreamingProvider
from .result import RunResult
from .tools import (
    FunctionTool,
    OutcomeUnknown,
    Tool,
    Toolbox,
    ToolContext,
    ToolFailure,
    ToolOutcome,
    tool,
)
from .types import (
    AssistantMessage,
    Message,
    ModelRequest,
    ModelResponse,
    ModelUsage,
    NamedToolChoice,
    Price,
    ProviderState,
    ReasoningDelta,
    ReasoningEffort,
    ResponseFormat,
    RunLimits,
    StopReason,
    StreamDelta,
    SystemMessage,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    ToolChoice,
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
    "CancelRequested",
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
    "ModelFailed",
    "ModelRequest",
    "ModelRequested",
    "ModelResponded",
    "ModelResponse",
    "ModelUsage",
    "NamedToolChoice",
    "OpenAICompatible",
    "OutcomeRequested",
    "OutcomeUnknown",
    "Price",
    "Provider",
    "ProviderError",
    "ProviderState",
    "ReasoningDelta",
    "ReasoningEffort",
    "Record",
    "ReplayError",
    "ResponseFormat",
    "RunBusyError",
    "RunFinished",
    "RunLimits",
    "RunResult",
    "RunStarted",
    "StopReason",
    "StorageError",
    "StreamDelta",
    "StreamingProvider",
    "SystemMessage",
    "TextDelta",
    "Tool",
    "ToolCall",
    "ToolCallDelta",
    "ToolChoice",
    "ToolContext",
    "ToolErrorKind",
    "ToolFailure",
    "ToolFinished",
    "ToolMessage",
    "ToolOutcome",
    "ToolSchema",
    "ToolStarted",
    "Toolbox",
    "Usage",
    "UserMessage",
    "tool",
]
