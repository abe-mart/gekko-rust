# ADR-0001: Record architecture decisions

- **Status:** Accepted
- **Date:** 2026-11-22
- **Spec refs:** §2.5, §22 Phase 0 task 10, §24 step 7

## Context
The spec requires architecture decision records and a written rationale for choices that shape
the numerical core and the GEKKO integration. Work is done largely by an AI agent across many
sessions, so decisions must be durable and discoverable.

## Decision
Keep ADRs in `docs/decisions/`, one per decision, using `0000-template.md`. Any change that
contradicts an Accepted ADR must first add a new ADR superseding it. `CLAUDE.md` instructs the
agent to read the ADR index before architectural changes.

## Consequences
Small overhead per decision; large savings in re-litigating choices across sessions.
