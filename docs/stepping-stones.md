# Stepping Stones

How this project is run: a product owner who writes no code steers it, and
Claude agents do the engineering. The clearer the work is to the owner, the
more freely the agents can run, and the better the owner can help with access,
money and decisions.

## The five parts

| Part | What it is | Where |
|---|---|---|
| **The path** | Milestones in plain words. Each answers one question, and each one makes the next possible | `project.md`, `milestones/` |
| **The line** | A timeline read from left to right, with today marked and steps filling in | `status/` |
| **The explainer** | One page per milestone: the problem, the milestone in brief, the work and what it found | Private page, linked from the status page |
| **The asks** | What is needed from the owner, each with a reason, options, a suggestion, a default and a date | "Decisions waiting" on the status page |
| **The freedom** | What the agents do without asking, and what always waits | Below |

## The loop

1. **Agree the next stone.** The agents propose it in plain words: the
   question, why it matters, what it will show, and what would stop it. The
   owner approves it.
2. **Work freely.** The agents build, test and review.
3. **Move the line.** The status page changes when a step finishes, a result
   lands, a date moves, something blocks, or a decision opens or closes.
4. **Explain it.** The explainer is ready before the milestone closes.
5. **Decide.** The owner reads it and writes three lines: what happened, why,
   what next. The choice is to go on, change course or stop.
6. **Review the process.** See below.

## Who decides what

| Agents, without asking | Always waits for the owner |
|---|---|
| Code, tests, reviews and merges | Spending money |
| Runs on the laptop and on free GPUs, within the limits in `CLAUDE.md` | Deleting anything |
| Private pages, status updates, issues | Publishing anything |
| Small choices inside an approved milestone, recorded in its Log | A new milestone, or a change of direction |

An unanswered ask takes its default on its date. Defaults never spend, delete
or publish.

## The explainer

For a reader who has never seen the project and writes no code. In this order:

1. **Headline:** the finding as a sentence, then a short paragraph with the
   main numbers.
2. **The problem:** what the project is trying to solve, and the part of it
   this milestone takes on.
3. **The milestone in brief:** where it sits on the path, the question, why it
   matters, the answer.
4. **The work:** what was done, in three to five steps, then the findings with
   real pictures and simple charts.
5. **What it does not show:** the limits, stated as plainly as the result.
6. **What comes next,** and a link to the milestone file with the numbers.

Every number comes from the milestone file. The page starts private. A public
post is a separate decision, and the owner rewrites it first. Pictures from the
footage stay out of this repository until publishing is approved.

**Newcomer read, before the owner sees it.** One reader with no background gets
only the page and reports what they had to guess at, what they would ask first,
and any statements that disagree. Each point is checked before it is acted on: a
reader can misread, or suggest wording that is not true.

## Keeping the line honest

- `shared/aerial_search/tests/test_status.py` fails when a milestone Log is
  newer than the status page, or a finished milestone has no explainer.
- The page itself shows a warning when it is more than seven days old.
- The live page is a copy. After each merge that changes `status/`, it is
  updated from `main` (`CLAUDE.md`, "Status page").

## The review after each milestone

Three lines in the milestone's Log when it closes:

- **Helped:** what made the work faster or clearer.
- **Got in the way:** what caused waiting, confusion or rework.
- **Change:** at most one change to this file, made in the same pull request.
