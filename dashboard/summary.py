"""A few plain sentences about a period, calculated from the data."""

import pandas as pd

from dashboard import data

FEW = 30  # with fewer negative reviews than this, shares jump around too much to compare


def _direction(change: float, up: str, down: str, small: float) -> str | None:
    if pd.isna(change) or abs(change) < small:
        return None
    return up if change > 0 else down


def sentences(reviews: pd.DataFrame, view: data.View) -> list[str]:
    now = data.within(reviews, view.now)
    if now.empty:
        return ["Nobody wrote a review in this period."]
    before = data.within(reviews, view.before) if view.before else now.iloc[:0]
    than = view.versus.removeprefix("vs. ") if view.versus else ""
    found = []

    text = f"People wrote **{len(now):,} review{'s' if len(now) != 1 else ''}**"
    if len(before):
        change = (len(now) / len(before) - 1) * 100
        word = _direction(change, "more", "fewer", 1)
        text += f", {abs(change):.2f}% {word} than {than}" if word else f", about the same as {than}"
    text += f", and gave **{now['score'].mean():.2f} stars** on average"
    if len(before):
        change = now["score"].mean() - before["score"].mean()
        word = _direction(change, "up", "down", 0.01)
        text += f" ({word} {abs(change):.2f})" if word else " (no change)"
    found.append(text + ".")

    bad, bad_before = data.negative(now), data.negative(before)
    share = data.negative_share(now)
    if pd.notna(share):
        text = f"**{share:.2f}%** were negative"
        change = share - data.negative_share(before) if len(before) else float("nan")
        word = _direction(change, "up", "down", 0.01)
        found.append(text + (f", {word} {abs(change):.2f} points." if word else "."))

    if len(bad):
        shares = data.topic_counts(bad, every_mention=False) / len(bad) * 100
        top = shares.drop("other").sort_values(ascending=False)
        if top.iloc[0]:
            first, second = (data.TOPIC_LABELS[t] for t in top.index[:2])
            text = f"The biggest complaint was **{first}** ({top.iloc[0]:.2f}% of negative reviews)"
            if top.iloc[0] == top.iloc[1]:
                text = f"The biggest complaints were **{first}** and **{second}** ({top.iloc[0]:.2f}% of negative reviews each)"
            elif top.iloc[1]:
                text += f", then {second} ({top.iloc[1]:.2f}%)"
            found.append(text + ".")
        if min(len(bad), len(bad_before)) >= FEW:
            moved = shares - data.topic_counts(bad_before, every_mention=False) / len(bad_before) * 100
            moved = moved.drop("other").sort_values()
            if moved.iloc[-1] >= 3:
                found.append(f"**{data.TOPIC_LABELS[moved.index[-1]]}** grew the most, by {moved.iloc[-1]:.2f} points.")

    if view.now.grain != "Daily":
        unusual = data.unusual_days(reviews, view.now.start, view.now.end)
        if len(unusual):
            worst = unusual.loc[unusual["negative"].idxmax()]
            days = f"{len(unusual)} unusual days, the worst being" if len(unusual) > 1 else "One unusual day:"
            found.append(
                f"{days} **{worst['day'].day} {worst['day']:%b}**, with {worst['negative']} negative reviews instead of "
                f"about {worst['usual']:.2f}. The biggest complaint that day was {data.TOPIC_LABELS[worst['topic']]}."
            )
    return found
