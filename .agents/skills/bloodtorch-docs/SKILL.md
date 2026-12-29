---
name: bloodtorch-docs
description: Maintain BloodTorch documentation with every change. Trace changed behavior to commands, examples, contracts, tests, evidence and agent guides. Explain when the current documentation remains accurate.
---

# Maintain documentation with the change

1. Read the diff against the agreed base, including new files. Identify affected readers and what they need to do differently. Start from the [root guide](../../../AGENTS.md) and [documentation index](../../../docs/README.md).
2. Update the governing guide in the same change. Check the [project profile](../../../docs/stack.md), [public examples](../../../examples/AGENTS.md), [worker protocol](../../../runtime/README.md), [coverage map](../../../docs/test-coverage.md), [verification guide](../../../verify/AGENTS.md) and relevant scoped guides. Update the README and Unreleased notes for user-visible changes. Preserve historical release claims and [raw evidence](../../../benchmarks/AGENTS.md).
3. Check new directories against the root maintenance rule. Repair parent, child and index links when moving or removing a page. Use relative links and synthetic inputs. Verify flags, defaults, prerequisites, failure examples and hardware limits against the actual scripts.
4. For example, changing a BTA1 refusal calls for matching loader tests, the worker adapter check and the file description. Renaming a private local variable may leave every documented contract intact. In that case explain why no documentation edit is needed.

Report updated paths and the checks that support each claim. Check relative links and anchors from the referring page. Run the relevant documented commands and the committed archive check as applicable. State any unverified results. Route rule changes to [setup review](../bloodtorch-setup-review/SKILL.md) and implementation or test changes to [code review](../bloodtorch-code-review/SKILL.md).
