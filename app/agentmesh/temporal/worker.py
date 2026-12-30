from collections.abc import Callable

from temporalio.client import Client
from temporalio.worker import Worker
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions

from app.core.config import settings

# Workflow files import their agent package, whose __init__ has import-time
# side effects (settings from .env, the openai client, tool registration).
# The sandbox re-imports all of that for every workflow, and on Python 3.14
# it fails (openai subclasses urllib.request.Request; settings reads .env via
# pathlib; tools would register twice), so the worker could not start.
# Our own modules are loaded once, outside the sandbox. Tradeoff: workflow
# determinism now rests on code review + replay tests, not sandbox proxies.
_RUNNER = SandboxedWorkflowRunner(
    restrictions=SandboxRestrictions.default.with_passthrough_modules("app", "openai")
)


async def run_worker(
    client: Client,
    task_queue: str,
    workflows: list[type],
    activities: list[Callable],
    max_concurrent_activities: int | None = None,
    max_concurrent_workflow_tasks: int | None = None,
) -> None:
    """Start a Temporal Worker that polls the given task queue.

    This function is agent-agnostic — it accepts workflows and activities
    as parameters. The caller (worker_runner.py) imports the agent's
    Workflow and Activity classes and passes them in.

    Args:
        max_concurrent_activities: Override for max concurrent activities.
            Defaults to settings.max_concurrent_activities.
        max_concurrent_workflow_tasks: Override for max concurrent workflow
            tasks. Defaults to Temporal SDK default (100).
    """
    worker = Worker(
        client=client,
        task_queue=task_queue,
        workflows=workflows,
        activities=activities,
        max_concurrent_activities=max_concurrent_activities or settings.max_concurrent_activities,
        max_concurrent_workflow_tasks=max_concurrent_workflow_tasks or 100,
        workflow_runner=_RUNNER,
    )
    await worker.run()
