"""Long-term memory on Graphiti, all on this machine: the embedded Relate graph (no server, no
docker) and every model call through one OpenAI-compatible gateway, such as InferRoute.

    pip install "meshloop[graphiti]" "graphiti-core[relate]"
    INFERROUTE_API_KEY=... python examples/memory_graphiti.py
    python examples/memory_graphiti.py --offline    # no network and no key: what CI runs

Settings, from the environment (--offline reads none of them):

    MESHLOOP_GATEWAY_URL   the gateway (default http://localhost:8070/v1, InferRoute)
    MESHLOOP_GATEWAY_KEY   the name of the variable that holds its key (default INFERROUTE_API_KEY)
    MESHLOOP_MODEL         the chat model, for the agent and for Graphiti's extraction
    MESHLOOP_EMBED_MODEL   the embedding model, and MESHLOOP_EMBED_DIM its dimension
    MESHLOOP_GRAPH         where the Relate graph lives (default ./memory.relate)

What it shows: two episodes about one customer, the second contradicting the first; Graphiti
extracts the facts and dates them, so recall shows the old address with the day it stopped
being true. Saving an episode again with its key stores nothing new. Then an agent answers with
the facts recalled into its first message, and the run is written back to memory with the run
as its source.

--offline runs the same steps with nothing leaving this machine: the graph lives in memory, the
agent's model is FakeLLM, and Graphiti's three clients are stand-ins (a model that finds no
facts in any episode, an embedder that hashes text, a reranker that keeps the order). So it
shows the wiring, not Graphiti's extraction: the episodes are stored, each once, and recall
finds nothing. CI runs it this way, so the example keeps working as graphiti-core and meshloop
change.

Two notes on graphiti-core itself. It sends anonymous usage telemetry unless
GRAPHITI_TELEMETRY_ENABLED=false: this example sets that unless you set it yourself, and
--offline sets it whatever you set. And Graphiti would build OpenAI clients of its own for any
client you leave out, so all three (model, embedder, reranker) are given here; the default
search fuses BM25 and embeddings by reciprocal rank, so each recall embeds its query (one call
to the embedding model, through the gateway) and never calls the reranker.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import math
import os
import typing
from datetime import UTC, datetime
from typing import Any

from meshloop import Agent, ModelRequest, ModelResponse, UserMessage
from meshloop.memory import GraphitiMemory, MemoryContext, remember_run, render_facts, split_input
from meshloop.testing import FakeLLM, reply

GROUP = "acme"
EPISODES = [  # (when it was said, what was said, its key)
    (
        datetime(2026, 1, 10, tzinfo=UTC),
        "user: Please ship all our orders to 12 Elm St, Springfield.\nassistant: Noted.",
        "address-1",
    ),
    (
        datetime(2026, 6, 2, tzinfo=UTC),
        "user: We moved. Ship everything to 9 Oak Ave, Springfield, from now on.\n"
        "assistant: Updated: your orders now ship to 9 Oak Ave.",
        "address-2",
    ),
]
QUESTION = "Where will my next order ship?"
SYSTEM = "You are Acme's support agent."


def model_name() -> str:
    return os.environ.get("MESHLOOP_MODEL", "llama-3.3-70b-versatile")


def gateway() -> tuple[str, str]:
    """The gateway's URL and key, read only when the example talks to it."""
    url = os.environ.get("MESHLOOP_GATEWAY_URL", "http://localhost:8070/v1")
    key = os.environ.get(os.environ.get("MESHLOOP_GATEWAY_KEY", "INFERROUTE_API_KEY")) or "none"
    return url, key


def gateway_clients() -> dict[str, Any]:
    """Graphiti's model, embedder and reranker, every call going to the gateway."""
    from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
    from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
    from graphiti_core.llm_client import LLMConfig, LLMRuntime, LLMTransport
    from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient

    url, key = gateway()
    model = model_name()
    config = LLMConfig(api_key=key, model=model, base_url=url)
    llm = OpenAIGenericClient(config=config)  # Chat Completions, which every gateway speaks
    embedder = OpenAIEmbedderConfig(
        api_key=key,
        base_url=url,
        embedding_model=os.environ.get("MESHLOOP_EMBED_MODEL", "nomic-embed-text"),
        embedding_dim=int(os.environ.get("MESHLOOP_EMBED_DIM", "768")),
    )
    return {
        "llm_runtime": LLMRuntime(model=LLMTransport(llm).model(model)),
        "embedder": OpenAIEmbedder(embedder),
        "cross_encoder": OpenAIRerankerClient(config=config),
    }


def offline_clients() -> dict[str, Any]:
    """Stand-ins for Graphiti's three clients, so that every step runs with no network and no
    key. The model finds nothing in any episode, which graphiti-core asks about in two
    prompts (the entities, then the facts, each a list); the vectors are hashes of the text."""
    from graphiti_core.cross_encoder.client import CrossEncoderClient
    from graphiti_core.embedder.client import EmbedderClient
    from graphiti_core.llm_client import LLMClient, LLMConfig, LLMRuntime, LLMTransport

    class FindsNothing(LLMClient):
        """Answers each prompt with an empty list for every list it asks for. A prompt that
        needs anything else is one this stand-in cannot answer, and it says so."""

        async def _generate_response(
            self, messages, response_model=None, max_tokens=0, model_size=None, *, model=None
        ):
            name = getattr(response_model, "__name__", "a prompt without a response model")
            fields = getattr(response_model, "model_fields", {})
            answer = {n: [] for n, f in fields.items() if typing.get_origin(f.annotation) is list}
            if not answer or any(f.is_required() and n not in answer for n, f in fields.items()):
                raise NotImplementedError(f"the offline model cannot answer {name}")
            return answer

    def vector(text: str) -> list[float]:
        values = [b / 255 for b in hashlib.sha256(text.encode()).digest()[:16]]
        norm = math.sqrt(sum(v * v for v in values)) or 1.0
        return [v / norm for v in values]

    class HashEmbedder(EmbedderClient):
        async def create(self, input_data):
            return vector(str(input_data[0] if isinstance(input_data, list) else input_data))

        async def create_batch(self, input_data_list):
            return [vector(text) for text in input_data_list]

    class KeepOrder(CrossEncoderClient):
        async def rank(self, query, passages):
            return [(passage, 1.0) for passage in passages]

    llm = FindsNothing(LLMConfig(model="offline"))
    return {
        "llm_runtime": LLMRuntime(model=LLMTransport(llm).model("offline")),
        "embedder": HashEmbedder(),
        "cross_encoder": KeepOrder(),
    }


def build_graphiti(offline: bool) -> Any:
    """A Graphiti on the embedded Relate graph: in memory with stand-in clients (offline), or
    in MESHLOOP_GRAPH with every model call going to the gateway."""
    if offline:
        os.environ["GRAPHITI_TELEMETRY_ENABLED"] = "false"  # offline: nothing leaves this machine
    else:
        os.environ.setdefault("GRAPHITI_TELEMETRY_ENABLED", "false")
    from graphiti_core import Graphiti
    from graphiti_core.driver.relate_driver import RelateDriver

    if offline:
        return Graphiti(RelateDriver(":memory:"), **offline_clients())
    graph = os.environ.get("MESHLOOP_GRAPH", "memory.relate")
    return Graphiti(RelateDriver(graph), **gateway_clients())


def offline_reply(request: ModelRequest) -> ModelResponse:
    """The offline agent's answer: how many recalled facts reached it. Each fact is one line
    of the memory block that opens its first message, and starts with "- "."""
    first = next(m.content for m in request.messages if isinstance(m, UserMessage))
    block, _ = split_input(first)
    facts = sum(line.startswith("- ") for line in block.splitlines())
    return reply(f"(offline model) I was given {facts} recalled facts.")


def build_agent(offline: bool) -> Agent:
    if offline:
        return Agent("offline", provider=FakeLLM(offline_reply), system=SYSTEM)
    url, key = gateway()
    return Agent(model_name(), base_url=url, api_key=key, system=SYSTEM)


async def main(offline: bool = False) -> None:
    graphiti = build_graphiti(offline)
    # An agent with a budget_usd that saves facts itself (memory_tools) also needs price= here, the
    # price of the extraction model. Without it the cost of a save is unknown, and the run ends.
    memory = GraphitiMemory(graphiti, source_type="message")
    agent = build_agent(offline)
    try:
        await graphiti.build_indices_and_constraints()
        for at, text, key in EPISODES:
            await memory.remember(text, group=GROUP, at=at, source="example", key=key)
        at, text, key = EPISODES[0]
        again = await memory.remember(text, group=GROUP, at=at, source="example", key=key)
        print(f"Saved the first episode again with its key: created={again.created}")

        facts = await memory.recall("Where do Acme's orders ship?", group=GROUP)
        print(render_facts(facts) if facts else "No facts recalled.")

        result = await MemoryContext(memory).arun(agent, QUESTION, group=GROUP)
        print(result.answer if result.ok else f"The run stopped: {result.stop_reason}")
        episode = await remember_run(memory, agent, result.run_id, group=GROUP)
        if episode is not None:
            print(f"Remembered the run, sourced to {episode.source}")
    finally:
        await agent.aclose()
        await graphiti.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Long-term memory on Graphiti.")
    parser.add_argument(
        "--offline", action="store_true", help="stand-ins for every model: no network, no key"
    )
    asyncio.run(main(offline=parser.parse_args().offline))
