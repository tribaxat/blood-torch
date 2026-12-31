---
name: bloodtorch-docs
description: Use for any request or question about whether the BloodTorch README files, changelog, docs or release notes are right and complete, such as "did you add this to the README and changelog", "update whatever docs need it" or "are the docs still correct". Also use before finishing any change or opening a pull request. Goes page by page through the main README, changelog, guides and indexes, and explains when a page remains accurate.
---

# Maintain documentation with the change

1. Read the diff against the agreed base, including new files. Identify affected readers and what they need to do differently. Start from the [root guide](../../../AGENTS.md) and [documentation index](../../../docs/README.md).
2. Go through every row below and decide: update it in the same change, or say why it stays accurate. Do not stop at the page nearest to the code. The main README is the page most people read and the easiest to miss.

| Page | Update it when |
| --- | --- |
| [Main README](../../../README.md) | Someone deciding whether to use BloodTorch would get a different answer: what it can do, supported hardware, install or start commands, examples, a headline benchmark. Also when work towards one of these has its first checked result |
| [Changelog](../../../CHANGELOG.md), Unreleased | A user would notice the change. Link the issue, state the effect and its limits |
| Guide of the feature in [docs](../../../docs/README.md) | Behavior, a flag, a default, a limit or a refusal changes |
| [Documentation index](../../../docs/README.md) | A page or measurement protocol is added, moved or gets another purpose |
| [Worker guide](../../../runtime/README.md) | A request, reply, session rule or file format it describes changes |
| [Public examples](../../../examples/AGENTS.md) | Their API, command, output or required grants change |
| [Coverage map](../../../docs/test-coverage.md) and [verification guide](../../../verify/AGENTS.md) | A check or its prerequisites change |
| [Project profile](../../../docs/stack.md) and scoped `AGENTS.md` guides | Layout, toolchain, a contract or a local rule changes |
| README of a [benchmark record](../../../benchmarks/AGENTS.md) | A run is added, or a later finding limits an earlier one. Never edit the raw files |

3. Search all Markdown files for the old name, number, command or claim. One fact is often stated on several pages. Preserve historical release claims.
4. In the main README, keep the text short, put it where that reader looks and link the guide for details. Say what works and what does not work yet, so that unfinished work does not read as a feature. Take every number from a linked record and keep its strength: "most" does not become "all", and a measured part does not become the whole.
5. Check new directories against the root maintenance rule. Repair parent, child and index links when moving or removing a page. Use relative links and synthetic inputs. Verify flags, defaults, prerequisites, failure examples and hardware limits against the actual scripts.

For example, the first run on an AMD GPU (#108) reached the changelog and the Vulkan guide, while the main README did not mention Vulkan until the owner asked. Changing a BTA1 refusal calls for matching loader tests, the worker adapter check and the file description. Renaming a private local variable may leave every page accurate. Then one sentence saying so is enough.

Report each row as updated or unchanged with the reason, and the checks that support each claim. Check relative links and anchors from the referring page. Run the relevant documented commands and the committed archive check as applicable. State any unverified results. Route rule changes to [setup review](../bloodtorch-setup-review/SKILL.md) and implementation or test changes to [code review](../bloodtorch-code-review/SKILL.md).
