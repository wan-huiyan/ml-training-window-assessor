#!/usr/bin/env python3
"""Count the usable monthly target dates for each model output.

A target date d (the first of a month) counts for an output when the whole label
window [d, d + lookforward] lies inside the time outcomes were recorded:

    d >= first target date
    d >= the date outcome recording began (or was backfilled to)
    d + lookforward <= the data cut-off

Example (the table in SKILL.md):

    valid_months.py --start 2025-01-01 --extended-start 2023-01-01 \
        --labels-from 2023-01-01 --data-through 2025-12-31 \
        --output upgrade=90 --output renew=180 --output cancel=270

Exit 0 with a table, exit 2 if the input cannot be used.
"""
import argparse
import sys
from datetime import date, timedelta


def month_starts(first, last):
    year, month = first.year, first.month
    if first.day > 1:
        year, month = (year + month // 12, month % 12 + 1)
    while (day := date(year, month, 1)) <= last:
        yield day
        year, month = (year + month // 12, month % 12 + 1)


def valid_dates(start, labels_from, data_through, lookforward_days):
    return list(month_starts(max(start, labels_from), data_through - timedelta(days=lookforward_days)))


def parse_output(text):
    name, _, days = text.partition("=")
    if not name or not days.isdigit() or int(days) <= 0:
        raise argparse.ArgumentTypeError(f"expected name=days with days above 0, got {text!r}")
    if "|" in name:
        raise argparse.ArgumentTypeError("an output name cannot contain | (it would break the table)")
    if int(days) > 36500:
        raise argparse.ArgumentTypeError(f"{days} days is more than 100 years")
    return name, int(days)


def table(start, labels_from, data_through, outputs, extended_start=None):
    head = ["Output", "Lookforward (days)", f"Last usable target date", f"Months from {start}"]
    if extended_start:
        head += [f"Months from {extended_start}", "Gain"]
    rows = [head, ["---"] * len(head)]
    for name, days in outputs:
        now = valid_dates(start, labels_from, data_through, days)
        longer = valid_dates(extended_start, labels_from, data_through, days) if extended_start else []
        latest = now or longer
        row = [name, str(days), str(latest[-1]) if latest else "none", str(len(now))]
        if extended_start:
            row += [str(len(longer)), f"+{len(longer) - len(now)}"]
        rows.append(row)
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Usable monthly target dates per output.")
    parser.add_argument("--start", type=date.fromisoformat, required=True, help="current first target date")
    parser.add_argument("--extended-start", type=date.fromisoformat, help="proposed earlier first target date")
    parser.add_argument("--labels-from", type=date.fromisoformat, required=True,
                        help="date from which outcomes are recorded or backfilled")
    parser.add_argument("--data-through", type=date.fromisoformat, required=True)
    parser.add_argument("--output", type=parse_output, action="append", required=True, metavar="NAME=DAYS")
    args = parser.parse_args(argv)
    problem = None
    if args.labels_from > args.data_through or args.start > args.data_through:
        problem = "the start and label dates must not be after the data cut-off"
    elif args.extended_start and args.extended_start >= args.start:
        problem = "--extended-start must be earlier than --start"
    elif len({name for name, _ in args.output}) != len(args.output):
        problem = "two outputs have the same name"
    if problem:
        print(f"COULD NOT CHECK: {problem}", file=sys.stderr)
        return 2
    print(table(args.start, args.labels_from, args.data_through, args.output, args.extended_start))
    return 0


if __name__ == "__main__":
    sys.exit(main())
