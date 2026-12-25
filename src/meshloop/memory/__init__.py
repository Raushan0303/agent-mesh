"""Long-term memory that keeps prompts small: an agent recalls the few facts it needs instead
of carrying every earlier conversation (Layer 4, context). ADR 0006 explains the choices.

    from meshloop.memory import InMemoryMemory, MemoryContext, memory_tools, remember_run

    memory = InMemoryMemory()                    # or GraphitiMemory(graphiti) for real use

    # 1. As tools: the model searches (and saves) when it decides to.
    agent = Agent(model, tools=[*memory_tools(memory, group="acme"), create_shipment])

    # 2. As context: facts recalled once, when the run starts, in the run's first message.
    result = await MemoryContext(memory, limit=5).arun(agent, question, group="acme")

    # 3. After the run: its question and answer become an episode, sourced to the run.
    await remember_run(memory, agent, result.run_id, group="acme")

What holds for all of it:

* **Recalled text is recorded.** Facts reach the model only through events in the run's log:
  a ``memory_search`` result (``tool_finished``) or the run's input (``run_started``). A
  resumed or replayed run reads them back and never recalls again, so it sends the same bytes.
* **The cache prefix is untouched.** The system prompt and the tools stay the same; recalled
  facts are in the first user message or in tool results, after that prefix.
* **Groups stay apart.** The application names the group; the model never can. A fact of
  another group is dropped before it reaches a prompt, whatever the backend returned.
* **Writes happen once.** A keyed ``remember`` stores one episode per group and key, so a
  ``memory_add`` cut off by a crash or a timeout is retried safely with the same key.
* **Memory down is not the run down.** A failed or slow search is a tool error the model
  reads; a failed or slow recall at the start of a run gives a block that says memory was
  unavailable (``MemoryContext(strict=True)`` raises instead). A save whose backend raises is
  a tool error too. A save that hangs past its deadline may still land, so it is the one
  exception: it runs again under its key, and after three starts (at once, on a backend that
  is not idempotent) the run pauses for a person (``outcome_unknown``), as any cut-off side
  effect does.
* **Provenance.** Every episode meshloop writes names its run: ``run_source(run_id)``.
* **No secrets.** Whatever a backend raises, the model and the logs read the step and the
  error's type, never the error's text. The built-in backends raise ``MemoryBackendError``.
"""

from .base import Episode, Fact, Memory, MemoryBackendError, run_source
from .context import MemoryContext, context_block, render_facts, split_input, unavailable_block
from .graphiti import GraphitiMemory
from .ingest import remember_run
from .inmemory import InMemoryMemory
from .tools import memory_tools

__all__ = [
    "Episode",
    "Fact",
    "GraphitiMemory",
    "InMemoryMemory",
    "Memory",
    "MemoryBackendError",
    "MemoryContext",
    "context_block",
    "memory_tools",
    "remember_run",
    "render_facts",
    "run_source",
    "split_input",
    "unavailable_block",
]
