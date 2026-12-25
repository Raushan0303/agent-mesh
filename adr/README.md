# Decision records

One file per decision that is expensive to change later. Each record states the problem,
the options with their costs, a recommendation, and what follows from the choice.

The **Decision** line is written by the project owner, not by the author of the options.
A record without that line is a proposal: the code may already follow the recommendation,
but it is not settled until the line is filled in.

| # | Decision | Status |
|---|---|---|
| [0001](0001-usage-and-cost.md) | How a run counts tokens and money | accepted |
| [0003](0003-sqlite-journal.md) | A SQLite journal with fenced leases | proposed |
| [0007](0007-shared-shapes-for-the-fix-round.md) | Shared shapes for the fix round: reservations, limits on resume, provider state, request settings, streaming | proposed |

Records 0002 to 0006 arrive with their modules, at milestones M1 to M5. Each gets its row
here when its file is in the tree.
