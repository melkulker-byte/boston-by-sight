"""Measures the search: of the top 10 results, how many really show what was asked for?"""

from dataclasses import dataclass

from .search import Search


@dataclass
class QueryScore:
    query: str
    correct: int
    checked: int
    shown: int

    @property
    def complete(self) -> bool:
        return self.checked == self.shown and self.shown > 0


def score(search: Search, labels: dict[str, dict[str, bool]], top: int = 10) -> list[QueryScore]:
    results = []
    for query, marks in sorted(labels.items()):
        ids = [photo["id"] for photo in search.find(query, top)]
        checked = [marks[i] for i in ids if i in marks]
        results.append(QueryScore(query, sum(checked), len(checked), len(ids)))
    return results


def report(results: list[QueryScore], top: int = 10) -> str:
    lines = [
        f"{r.query}: {r.correct} of {r.shown} right" if r.complete else f"{r.query}: {r.shown - r.checked} of the top {r.shown} still to check"
        for r in results
    ]
    # Half-checked searches would make the average look better or worse than it is.
    done = [r for r in results if r.complete]
    if done:
        average = sum(r.correct / r.shown for r in done) / len(done)
        lines.append(f"\nAverage over {len(done)} finished searches: {average:.0%} of the top {top} are right")
    else:
        lines.append("\nNo search is fully checked yet. Mark all of its top 10 as right or wrong on the page.")
    return "\n".join(lines)
