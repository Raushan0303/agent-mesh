# Decision records

One file per decision that is expensive to change later. Each record states the problem,
the options with their costs, a recommendation, and what follows from the choice.

The **Decision** line is written by the project owner, not by the author of the options.
A record without that line is a proposal: the code may already follow the recommendation,
but it is not settled until the line is filled in.

| # | Decision | Status |
|---|---|---|
| [0001](0001-usage-and-cost.md) | How a run counts tokens and money | accepted |
| [0002](0002-mcp-client.md) | How meshloop uses the tools of MCP servers | proposed |
| [0003](0003-sqlite-journal.md) | A SQLite journal with fenced leases | proposed |
| [0004](0004-opentelemetry.md) | How a run becomes an OpenTelemetry trace | proposed |
| [0005](0005-evals.md) | Evals: resumable trials, budgets and baselines | proposed |
| [0006](0006-memory.md) | Long-term memory: what an agent recalls, where it enters the prompt, how it is recorded | proposed |
| [0007](0007-shared-shapes-for-the-fix-round.md) | Shared shapes for the fix round: reservations, limits on resume, provider state, request settings, streaming | proposed |
| [0008](0008-postgres-journal.md) | A Postgres journal with fenced leases and a tenant on every row | proposed |
| [0009](0009-context-and-loop-shapes.md) | Context and loop shapes: a context limit, long results kept in the log, one side effect at a time | proposed |
| [0010](0010-security-modules.md) | Security modules: egress, redaction, secrets, the taint gate, the sandbox and the threat model | proposed |
| [0011](0011-compaction.md) | Compaction in the loop: a summary in the prompt, the whole run in the log | proposed |
