"""Long-term memory on Graphiti, all on this machine: the embedded Relate graph (no server, no
docker) and every model call through one OpenAI-compatible gateway, such as InferRoute.

    pip install "meshloop[graphiti]" "graphiti-core[relate]"
    INFERROUTE_API_KEY=... python examples/memory_graphiti.py

Settings, from the environment:

    MESHLOOP_GATEWAY_URL   the gateway (default http://localhost:8070/v1, InferRoute)
    MESHLOOP_GATEWAY_KEY   the name of the variable that holds its key (default INFERROUTE_API_KEY)
    MESHLOOP_MODEL         the chat model, for the agent and for Graphiti's extraction
    MESHLOOP_EMBED_MODEL   the embedding model, and MESHLOOP_EMBED_DIM its dimension
    MESHLOOP_GRAPH         where the Relate graph lives (default ./memory.relate)

What it shows: two episodes about one customer, the second contradicting the first; Graphiti
extracts the facts and dates them, so recall shows the old address with the day it stopped
being true. Then an agent answers with the facts recalled into its first message, and the run
is written back to memory with the run as its source.

Two notes on graphiti-core itself. It sends anonymous usage telemetry unless
GRAPHITI_TELEMETRY_ENABLED=false. And Graphiti would build OpenAI clients of its own for any
client you leave out, so all three (model, embedder, reranker) are given here; the default
search fuses BM25 and embeddings by reciprocal rank, so each recall embeds its query (one call
to the embedding model, through the gateway) and never calls the reranker.
"""

from __future__ import annotations

import asyncio
import os
from datetime import UTC, datetime
from typing import Any

from meshloop import Agent
from meshloop.memory import GraphitiMemory, MemoryContext, remember_run, render_facts

GATEWAY = os.environ.get("MESHLOOP_GATEWAY_URL", "http://localhost:8070/v1")
KEY = os.environ.get(os.environ.get("MESHLOOP_GATEWAY_KEY", "INFERROUTE_API_KEY")) or "none"
MODEL = os.environ.get("MESHLOOP_MODEL", "llama-3.3-70b-versatile")
EMBED_MODEL = os.environ.get("MESHLOOP_EMBED_MODEL", "nomic-embed-text")
EMBED_DIM = int(os.environ.get("MESHLOOP_EMBED_DIM", "768"))
GRAPH = os.environ.get("MESHLOOP_GRAPH", "memory.relate")


def build_graphiti() -> Any:
    """A Graphiti on the embedded Relate graph, with every model call going to GATEWAY."""
    from graphiti_core import Graphiti
    from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
    from graphiti_core.driver.relate_driver import RelateDriver
    from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
    from graphiti_core.llm_client import LLMConfig, LLMRuntime, LLMTransport
    from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient

    config = LLMConfig(api_key=KEY, model=MODEL, base_url=GATEWAY)
    llm = OpenAIGenericClient(config=config)  # Chat Completions, which every gateway speaks
    return Graphiti(
        RelateDriver(GRAPH),
        llm_runtime=LLMRuntime(model=LLMTransport(llm).model(MODEL)),
        embedder=OpenAIEmbedder(
            OpenAIEmbedderConfig(
                api_key=KEY, base_url=GATEWAY, embedding_model=EMBED_MODEL, embedding_dim=EMBED_DIM
            )
        ),
        cross_encoder=OpenAIRerankerClient(config=config),
    )


async def main() -> None:
    graphiti = build_graphiti()
    memory = GraphitiMemory(graphiti, source_type="message")
    agent = Agent(MODEL, base_url=GATEWAY, api_key=KEY, system="You are Acme's support agent.")
    try:
        await graphiti.build_indices_and_constraints()
        await memory.remember(
            "user: Please ship all our orders to 12 Elm St, Springfield.\nassistant: Noted.",
            group="acme",
            at=datetime(2026, 1, 10, tzinfo=UTC),
            source="example",
            key="address-1",
        )
        await memory.remember(
            "user: We moved. Ship everything to 9 Oak Ave, Springfield, from now on.\n"
            "assistant: Updated: your orders now ship to 9 Oak Ave.",
            group="acme",
            at=datetime(2026, 6, 2, tzinfo=UTC),
            source="example",
            key="address-2",
        )
        print(render_facts(await memory.recall("Where do Acme's orders ship?", group="acme")))

        result = await MemoryContext(memory).arun(
            agent, "Where will my next order ship?", group="acme"
        )
        print(result.answer)
        await remember_run(memory, agent, result.run_id, group="acme")
    finally:
        await agent.aclose()
        await graphiti.close()


if __name__ == "__main__":
    asyncio.run(main())
