# Security policy

## Reporting a vulnerability

Please report a vulnerability privately, through GitHub's private vulnerability reporting:
the "Report a vulnerability" button on this repository's Security tab. Do not open a public
issue, pull request or discussion for it.

Say what you found, which version or commit, and how to reproduce it; a failing test or a
short script helps most. Never include a real API key or other credential in a report.

What happens next (default taken 2026-12-26, owner to confirm):

- You get an answer within 7 days, saying whether we can reproduce it.
- A confirmed issue is fixed on `master` first, with a test that fails without the fix, and
  noted in [CHANGELOG.md](CHANGELOG.md) once the fix is public.
- We agree with you when the issue is made public, and credit you if you wish.

## Supported versions

meshloop has not had its first release yet. Until it does, only the latest commit on
`master` gets security fixes. After the first release, the latest release will.

## Scope

In scope: the `meshloop` package under `src/meshloop` and what it ships: the agent loop, its
journals, the tool runner, the providers, the MCP client, and the CI workflows in
`.github/workflows`.

Out of scope: the older platform code under `app/`, which is not part of the package and is
never installed by it, and the services a run talks to (model providers, MCP servers), whose
issues go to their own maintainers.

[THREAT_MODEL.md](THREAT_MODEL.md) lists each threat meshloop defends against, the defence,
the test that checks it, and the risks it leaves to you. The limits it lists (what the egress guard,
redaction, the taint gate and the sandbox do not catch) are known. So is each attack that
[the injection suite](tests/injection/RESULTS.md) says gets through. A way past a defence that it does not list is a
vulnerability, and we want to hear about it: a registered secret that meshloop writes in clear in
one of the forms it promises to mask, a request a guarded client should have refused, code that
gets out of the sandbox because of how meshloop starts it.
