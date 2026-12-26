## **Usage Example**

This is a step-by-step guide to running the end-to-end pipeline for **"A Functional Representation of Credit Behavior for Probability of Default Modeling"** (Brunholm, Højgaard, Nielsen and Sauri, 2026). The example builds the seven input tables synthetically, reads the study configuration from `config.yaml`, checks both with the pipeline's own rules, and runs the study through its top-level function, `orchestrate_end_to_end`.

**Assumptions.**

1. **A single notebook.** All the callables are defined in one Jupyter notebook, `functional_representation_of_credit_behavior_for_probability_of_default_modeling_draft.ipynb`, and are in scope. There is no folder of `.py` modules to import. Run the notebook's cells first, then the cells below, in the same session.
2. **The last notebook cell.** The *Study Execution* cell defines three helper functions that Steps 3 and 4 reuse: `build_example_config`, `_accept_example_split_sum` and `_remember_example_results`. It also runs the pipeline once on the notebook's own invented borrowers, which takes about 15 minutes. To save that time, run only its function definitions.
3. **The configuration.** `config.yaml` is in the working directory. It holds the same values as the notebook's `STUDY_CONFIG` dictionary.
4. **Extra packages.** Beyond the notebook's own imports, the example needs `Faker` and `PyYAML`. It also needs Python 3.11 or later.
5. **Synthetic data.** The paper's data belong to the Danish mortgage bank Nykredit and are confidential. Every borrower, account and payment below is invented, so the results show that the pipeline works and say nothing about the paper's findings.

**The inputs of `orchestrate_end_to_end`.**

| Parameter | Type | Content | Default |
| --- | --- | --- | --- |
| `TX` | `pd.DataFrame` | Transaction ledger, from which each balance $B_{k,l}(t)$ is rebuilt | Required |
| `ACC` | `pd.DataFrame` | Account master: the account type $A_{k,l}(t)$, opening and closing dates | Required |
| `CLM` | `pd.DataFrame` | Credit-limit events: the limit or amount due $C_{k,l}(t)$ | Required |
| `BOR` | `pd.DataFrame` | Borrower master, with the origination date $t_{0,l}$ | Required |
| `HHD` | `pd.DataFrame` | Household memberships over time | Required |
| `DEF` | `pd.DataFrame` | Default events under the seven criteria of Section 2.1 | Required |
| `CAL` | `pd.DataFrame` | Danish banking-day calendar | Required |
| `STUDY_CONFIG` | `Mapping[str, Any]` | The study configuration, read here from `config.yaml` | Required |
| `overrides` | `Mapping[str, Any]` or `None` | Changes to the few settings the function allows to be changed | `None` |

### **Step 1: Synthetic Data Generation (the seven input tables)**

The tables have exactly the columns and types that `config.yaml` declares under `raw_input_schemas`.

**Methodology:**

1.  **Borrowers.** There are 260 development borrowers, who start in 2016, and 120 out-of-time borrowers, who start between 2020 and mid-2022. `Faker` draws the identifiers, the dates and the yes/no choices; NumPy draws the amounts.
2.  **Accounts.** Every borrower has a credit account (type 2) and a deposit account (type 1). About one in four also has an instalment loan (type 3).
3.  **Loans.** A loan opens with $B=-C$, where $C$ is the amount due. Each quarterly instalment raises $B$ and lowers $C$ by the same amount, so the available funds of Eq. (1), $L=B+C$, stay at zero.
4.  **Payments within the month.** Rent leaves on the first banking day, bills on the seventh, card purchases follow weekly, and salary arrives on the last banking day. The balance therefore moves within each month in a way that a month-end value does not show.
5.  **Defaults.** Before four defaults in five, the credit account comes under growing strain for about a year. The fifth comes without warning, and half of the borrowers who never default also have a period of strain, so the models cannot separate the two groups perfectly. About 45 percent of borrowers default at some time. This is far above any real portfolio, and it is needed to give a small sample enough defaults.
6.  **Ledger states.** Each borrower has one card purchase that is later reversed and one that is rejected. The reversed purchase and its reversal cancel out, and the pipeline drops the rejected one.
7.  **Calendar.** Banking days are weekdays that are not Danish public holidays. Store Bededag counts as a holiday only until 2023, after which it was abolished.

The seed was chosen before any model was fitted, and only by counting defaults. The first seed tried gave 5 defaults in the test group and 7 in the out-of-time cohort. Seed 2026 gives 16 of 122 borrowers in the training group, 9 of 52 in validation, 6 of 42 in the test group and 14 of 69 out of time.

First come the settings, the declared columns and a function that turns rows into typed tables:

```python
# Import the typing names used in the signatures.
from typing import Any

# Import NumPy for the seeded amounts and the calendar arithmetic.
import numpy as np
# Import pandas for the seven tables.
import pandas as pd
# Import Faker for the identifiers, the dates and the yes/no draws.
from faker import Faker

# Fix one seed, so that every table is reproducible. This one gives every
# data split some defaults.
SEED: int = 2026
# Fix the number of development and out-of-time borrowers.
N_BORROWERS: dict[str, int] = {"dev": 260, "oot": 120}
# Fix the first and last origination date of each group.
ORIGINATION: dict[str, tuple[str, str]] = {
    "dev": ("2016-01-04", "2016-08-01"), "oot": ("2020-01-06", "2022-06-30"),
}
# Fix the first and last default date of each group.
DEFAULTS: dict[str, tuple[str, str]] = {
    "dev": ("2017-10-02", "2020-12-18"), "oot": ("2021-03-01", "2025-12-19"),
}
# Fix the share of borrowers who default at some time (far above the
# paper's cohorts, because a small sample needs enough defaults).
DEFAULTER_SHARE: float = 0.45
# Fix the last day covered by the calendar and by the default log.
EXTRACT_DATE: pd.Timestamp = pd.Timestamp("2025-12-31")
# Name the pandas type of a text column and of a date column.
TEXT, DATE = "object", "datetime64[ns]"
# Declare the columns and types of TX, the transaction ledger.
TX_COLUMNS: dict[str, str] = {
    "txn_id": TEXT, "account_id": TEXT, "counterparty_account_id": TEXT,
    "borrower_id": TEXT, "household_id": TEXT, "txn_timestamp": DATE,
    "amount": "float64", "currency": TEXT, "txn_type_code": TEXT,
    "is_internal_transfer": "bool", "channel": TEXT, "txn_state": TEXT,
    "reversal_of": TEXT, "fx_rate_to_dkk": "float64",
}
# Declare the columns and types of ACC, the account master.
ACC_COLUMNS: dict[str, str] = {
    "account_id": TEXT, "borrower_id": TEXT, "household_id": TEXT,
    "account_type_code": "int64", "has_credit_line": "bool",
    "valid_from": DATE, "valid_to": DATE, "change_source": TEXT,
    "open_date": DATE, "close_date": DATE, "opening_balance": "float64",
    "currency": TEXT, "close_balance": "float64",
}
# Declare the columns and types of CLM, the credit-limit events.
CLM_COLUMNS: dict[str, str] = {
    "limit_event_id": TEXT, "account_id": TEXT, "effective_date": DATE,
    "credit_limit_new": "float64", "credit_limit_prev": "float64",
    "event_reason_code": TEXT, "delta_amount": "float64",
    "account_type_at_event": "int64",
}
# Declare the columns and types of BOR, the borrower master.
BOR_COLUMNS: dict[str, str] = {
    "borrower_id": TEXT, "household_id": TEXT, "loan_origination_ts": DATE,
    "first_product_code": TEXT, "customer_segment": TEXT,
    "attrition_ts": DATE,
}
# Declare the columns and types of HHD, the household memberships.
HHD_COLUMNS: dict[str, str] = {
    "household_id": TEXT, "borrower_id": TEXT, "effective_from": DATE,
    "effective_to": DATE, "role_in_household": TEXT,
}
# Declare the columns and types of DEF, the default events.
DEF_COLUMNS: dict[str, str] = {
    "default_event_id": TEXT, "borrower_id": TEXT, "account_id": TEXT,
    "event_timestamp": DATE, "criterion_code": "int64",
    "dpd_count": "float64", "npv_loss_pct": "float64",
    "exposure_amount": "float64", "cure_flag": "bool",
    "criterion_application_source": TEXT, "default_event_semantics": TEXT,
    "first_default_event_ts": DATE,
}


def to_table(
    rows: list[dict[str, Any]], columns: dict[str, str]
) -> pd.DataFrame:
    """
    Turn a list of rows into a table with declared columns and types.

    Parameters
    ----------
    rows : list[dict[str, Any]]
        One dictionary per row; an absent key becomes a missing value.
    columns : dict[str, str]
        Column names, in order, with their pandas types.

    Returns
    -------
    pd.DataFrame
        The table, with exactly the declared columns and types.

    Raises
    ------
    ValueError
        If there are no rows, or a row holds an undeclared column.
    """
    # Reject an empty table, which the pipeline cannot use.
    if not rows:
        # Say what is missing.
        raise ValueError("at least one row is required")
    # Collect any column that the schema does not declare.
    unknown = set().union(*rows) - set(columns)
    # Reject undeclared columns, as the pipeline's schema check does.
    if unknown:
        # Name the undeclared columns.
        raise ValueError(f"undeclared columns: {sorted(unknown)}")
    # Build the table in schema order and set every type.
    return pd.DataFrame(rows, columns=list(columns)).astype(columns)
```

The next two functions build `CAL`. The columns `month_bd_index` and `month_bd_count` are $j$ and $k_{m}$ in the relative time of Eq. (18), $\tau_{j}^{(m)}=j/k_{m}+(m-1)$:

```python
def danish_holidays(year: int) -> dict[pd.Timestamp, str]:
    """
    Return the Danish public holidays of one year.

    Parameters
    ----------
    year : int
        Calendar year from 1900 to 2099.

    Returns
    -------
    dict[pd.Timestamp, str]
        Holiday names by date.

    Raises
    ------
    ValueError
        If the year is outside the range of the Easter rule.
    """
    # Reject years for which the short Easter rule is not valid.
    if not 1900 <= year <= 2099:
        # Name the year.
        raise ValueError(f"year must be 1900 to 2099, got {year}")
    # Find the age of the moon (Gauss's rule with its two exceptions).
    moon = (19 * (year % 19) + 24) % 30
    # Find the days from that full moon to the following Sunday.
    sunday = (2 * (year % 4) + 4 * (year % 7) + 6 * moon + 5) % 7
    # Apply the exceptions for a very late Easter.
    if sunday == 6 and (moon == 29 or (moon == 28 and year % 19 > 10)):
        # Move Easter one week earlier.
        sunday -= 7
    # Count Easter Sunday from 22 March.
    easter = pd.Timestamp(year, 3, 22) + pd.Timedelta(days=moon + sunday)
    # List the holidays that move with Easter, as days from Easter Sunday.
    # Task 8 checks these names, so keep the spelling.
    moving = {
        -3: "Skærtorsdag", -2: "Langfredag", 1: "Anden Påskedag",
        39: "Kristi Himmelfartsdag", 49: "Pinsedag", 50: "2. Pinsedag",
    }
    # Store Bededag was a public holiday until 2023.
    if year <= 2023:
        # Add the fourth Friday after Easter.
        moving[26] = "Store Bededag"
    # Convert the offsets to dates.
    holidays = {
        easter + pd.Timedelta(days=days): name
        for days, name in moving.items()
    }
    # Add New Year's Day.
    holidays[pd.Timestamp(year, 1, 1)] = "Nytårsdag"
    # Add Christmas Day.
    holidays[pd.Timestamp(year, 12, 25)] = "Juledag"
    # Add the day after Christmas Day.
    holidays[pd.Timestamp(year, 12, 26)] = "2. Juledag"
    # Return the holidays by date.
    return holidays


def make_calendar(first: str, last: str) -> pd.DataFrame:
    """
    Build CAL, the Danish banking-day calendar.

    Parameters
    ----------
    first, last : str
        First and last calendar date, both included. Use whole months.

    Returns
    -------
    pd.DataFrame
        One row per calendar day. ``month_bd_index`` is j and
        ``month_bd_count`` is k_m in Eq. (18).

    Raises
    ------
    ValueError
        If the first date is not before the last date.
    """
    # Reject an empty or reversed date range.
    if pd.Timestamp(first) >= pd.Timestamp(last):
        # Name both dates.
        raise ValueError(f"{first} must be before {last}")
    # List every calendar day.
    days = pd.date_range(first, last, freq="D").astype(DATE)
    # Collect the holidays of every year in the range.
    holidays: dict[pd.Timestamp, str] = {}
    # Visit each year once.
    for year in days.year.unique():
        # Add that year's holidays.
        holidays.update(danish_holidays(int(year)))
    # Start the table with the dates.
    calendar = pd.DataFrame({"calendar_date": days})
    # Name the holiday of each date; other dates stay missing.
    names = [holidays.get(day) for day in days]
    # A banking day is a weekday that is not a holiday.
    is_open = np.array(days.dayofweek < 5) & np.array(
        [name is None for name in names]
    )
    # Store the banking-day flag.
    calendar["is_banking_day"] = is_open
    # Store the holiday names.
    calendar["holiday_name"] = pd.Series(names, dtype=TEXT)
    # Find the next banking day after each date.
    following = calendar["calendar_date"].where(is_open).bfill()
    # Keep it for closed days only: batched entries post on that day.
    calendar["succeeding_bd"] = following.mask(is_open)
    # Group the banking-day flags by calendar month.
    by_month = calendar.groupby(days.to_period("M"))["is_banking_day"]
    # Number the banking days within the month: j in Eq. (18).
    index = by_month.cumsum().astype("Int64")
    # Leave the number empty on closed days.
    calendar["month_bd_index"] = index.where(is_open)
    # Count the banking days of the month: k_m in Eq. (18).
    count = by_month.transform("sum").astype("Int64")
    # Leave the count empty on closed days.
    calendar["month_bd_count"] = count.where(is_open)
    # Name the version of the calendar.
    calendar["calendar_schema_version"] = "synthetic-dk-v1"
    # Store the version as plain text.
    calendar["calendar_schema_version"] = calendar[
        "calendar_schema_version"
    ].astype(TEXT)
    # Return the calendar.
    return calendar
```

These functions draw one borrower and build that borrower's rows for `ACC`, `CLM`, `TX` and `DEF`:

```python
def make_borrower(
    fake: Faker, rng: np.random.Generator, group: str, household: str | None
) -> dict[str, Any]:
    """
    Draw the fixed facts of one synthetic borrower.

    Parameters
    ----------
    fake : Faker
        Seeded Faker, used for identifiers, dates and yes/no draws.
    rng : np.random.Generator
        Seeded generator, used for amounts.
    group : str
        ``"dev"`` or ``"oot"``.
    household : str | None
        Household to join as co-borrower; ``None`` starts a new one.

    Returns
    -------
    dict[str, Any]
        Identifiers, dates, amounts and the low point of the balance.

    Raises
    ------
    ValueError
        If the group is unknown.
    """
    # Reject an unknown group.
    if group not in N_BORROWERS:
        # Name the group.
        raise ValueError(f"unknown group {group!r}")
    # Read the origination range as dates.
    start, stop = (pd.Timestamp(day) for day in ORIGINATION[group])
    # Draw the origination date t_0.
    origin = pd.Timestamp(fake.date_between_dates(start, stop))
    # Read the default range as dates.
    first, last = (pd.Timestamp(day) for day in DEFAULTS[group])
    # Let no default happen in the first 13 months.
    first = max(first, origin + pd.DateOffset(months=13))
    # Draw a date on which the account may come under strain.
    event = pd.Timestamp(fake.date_between_dates(first, last))
    # Draw whether the borrower defaults on that date.
    defaults = fake.pybool(truth_probability=round(100 * DEFAULTER_SHARE))
    # One default in five gives no warning; half of the other borrowers
    # have a temporary strain without a default.
    strained = fake.pybool(truth_probability=80 if defaults else 50)
    # Draw the monthly income in DKK.
    income = float(rng.uniform(18000.0, 45000.0))
    # Return the facts by name.
    return {
        "borrower_id": fake.unique.bothify("B#######"),
        "household_id": household or fake.unique.bothify("H#######"),
        "role": "co_borrower" if household else "primary",
        "origin": origin,
        "default_date": event if defaults else None,
        "low_point": event if strained else None,
        # Share of the credit limit in use at the low point.
        "depth": float(rng.uniform(0.6, 1.4) if defaults
                       else rng.uniform(0.2, 1.1)),
        "income": round(income, 2),
        "limit": round(income * float(rng.uniform(1.0, 2.5)), -3),
        "usual": round(income * float(rng.uniform(0.4, 1.6)), 2),
        "savings": round(float(rng.lognormal(9.0, 1.0)), 2),
        # One borrower in four also has an instalment loan.
        "principal": (round(income * float(rng.uniform(1.0, 4.0)), -3)
                      if fake.pybool(truth_probability=25) else 0.0),
        "credit_id": fake.unique.bothify("A########"),
        "savings_id": fake.unique.bothify("A########"),
        "loan_id": fake.unique.bothify("A########"),
    }


def account_rows(person: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Build the ACC rows of one borrower.

    Parameters
    ----------
    person : dict[str, Any]
        Facts returned by ``make_borrower``.

    Returns
    -------
    list[dict[str, Any]]
        A credit account (type 2), a deposit account (type 1) and, for
        some borrowers, a loan account (type 3).
    """
    # List identifier, account type and opening balance.
    accounts = [
        (person["credit_id"], 2, person["usual"]),
        (person["savings_id"], 1, person["savings"]),
    ]
    # A loan opens at B = -C, so that Eq. (1) gives L = B + C = 0.
    if person["principal"]:
        # Add the loan account.
        accounts.append((person["loan_id"], 3, -person["principal"]))
    # Return one current record per account.
    return [
        {
            "account_id": account_id,
            "borrower_id": person["borrower_id"],
            "household_id": person["household_id"],
            "account_type_code": code,
            "has_credit_line": code == 2,
            "valid_from": person["origin"],
            "change_source": "origination",
            "open_date": person["origin"],
            "opening_balance": opening,
            "currency": "DKK",
        }
        for account_id, code, opening in accounts
    ]


def limit_rows(
    person: dict[str, Any], due_days: list[pd.Timestamp]
) -> list[dict[str, Any]]:
    """
    Build the CLM rows of one borrower.

    Parameters
    ----------
    person : dict[str, Any]
        Facts returned by ``make_borrower``.
    due_days : list[pd.Timestamp]
        Instalment dates of the loan, if there is one.

    Returns
    -------
    list[dict[str, Any]]
        The limit granted at origination and, for a loan, the amount
        due after each quarterly instalment.
    """
    # List account, type, date, new value, old value and reason.
    events = [(person["credit_id"], 2, person["origin"],
               person["limit"], 0.0, "origination")]
    # Follow the amount due on the loan.
    if person["principal"]:
        # Start from the principal.
        due = person["principal"]
        # Record the principal at origination.
        events.append((person["loan_id"], 3, person["origin"],
                       due, 0.0, "origination"))
        # Repay one twentieth of the principal each quarter.
        for day in due_days[:20]:
            # Compute the amount due after the instalment.
            left = round(due - person["principal"] / 20, 2)
            # Record the fall in the amount due.
            events.append((person["loan_id"], 3, day,
                           left, due, "quarterly_installment"))
            # Carry the new amount forward.
            due = left
    # Return one row per event.
    return [
        {
            "limit_event_id": f"L{account_id[1:]}-{number:02d}",
            "account_id": account_id,
            "effective_date": day,
            "credit_limit_new": new,
            "credit_limit_prev": old,
            "event_reason_code": reason,
            "delta_amount": round(new - old, 2),
            "account_type_at_event": code,
        }
        for number, (account_id, code, day, new, old, reason)
        in enumerate(events)
    ]


def ledger_rows(
    rng: np.random.Generator, person: dict[str, Any],
    months: list[list[pd.Timestamp]], due_days: list[pd.Timestamp],
) -> list[dict[str, Any]]:
    """
    Build the TX rows of one borrower, month by month.

    Parameters
    ----------
    rng : np.random.Generator
        Seeded generator for the amounts.
    person : dict[str, Any]
        Facts returned by ``make_borrower``.
    months : list[list[pd.Timestamp]]
        Banking days of each full month after origination.
    due_days : list[pd.Timestamp]
        Instalment dates of the loan, if there is one.

    Returns
    -------
    list[dict[str, Any]]
        The transactions in the order in which they were made.

    Notes
    -----
    Rent leaves on the first banking day, other bills on the seventh,
    card purchases follow weekly, and salary arrives on the last. The
    balance therefore falls within each month, which a month-end value
    does not show.
    """
    # Name the two everyday accounts.
    credit, savings = person["credit_id"], person["savings_id"]
    # Read the monthly income.
    income = person["income"]
    # Start the running balances from the opening balances.
    balance, saved = person["usual"], person["savings"]
    # Compute the quarterly instalment.
    instalment = round(person["principal"] / 20, 2)
    # Collect day, hour, account, other account, amount and type.
    posts: list[tuple[Any, ...]] = []
    # Visit every full month after origination.
    for days in months:
        # Assume no strain.
        strain = 0.0
        # Strain builds up from 15 to 4 months before the low point.
        if person["low_point"] is not None:
            # Measure the months left to the low point.
            left = (person["low_point"] - days[-1]).days / 30.4
            # Let strain fade twice as fast after it.
            distance = left if left > 0 else -2.0 * left
            # Turn the distance into a share between 0 and 1.
            strain = min(max((15.0 - distance) / 11.0, 0.0), 1.0)
        # Find the payday balance the borrower ends up with.
        target = ((1.0 - strain) * person["usual"]
                  - strain * person["depth"] * person["limit"])
        # Fix the rent and draw the other bills.
        rent, bills = 0.30 * income, float(rng.uniform(0.12, 0.20)) * income
        # Save a little, or draw on savings under strain.
        moved = -0.25 * saved if strain > 0.2 else 0.03 * income
        # Spend what brings the payday balance towards the target.
        spend = (income - rent - bills - moved
                 + 0.6 * (balance - target)
                 + float(rng.normal(0.0, 0.06 * income)))
        # Keep a minimum level of spending.
        spend = max(spend, 0.15 * income)
        # Split the spending over four weeks.
        weeks = spend * rng.dirichlet(np.full(4, 8.0))
        # Pay the rent on the first banking day.
        month = [(days[0], 8, credit, None, -rent, "direct_debit")]
        # Pay the bills on the seventh banking day.
        month.append((days[6], 9, credit, None, -bills, "direct_debit"))
        # Add one card purchase per week.
        month += [
            (days[3 + 4 * week], 12 + week, credit, None, -float(part),
             "card_purchase") for week, part in enumerate(weeks)
        ]
        # Receive the salary on the last banking day.
        month.append((days[-1], 7, credit, None, income, "salary_credit"))
        # Move money between the credit account and the savings.
        month += [
            (days[-1], 10, credit, savings, -moved, "internal_transfer"),
            (days[-1], 10, savings, credit, moved, "internal_transfer"),
        ]
        # Pay the loan instalment when one is due this month.
        if person["principal"] and days[0] in due_days[:20]:
            # B rises as C falls, so that L of the loan stays 0.
            month += [
                (days[0], 0, credit, person["loan_id"], -instalment,
                 "installment"),
                (days[0], 0, person["loan_id"], credit, instalment,
                 "installment"),
            ]
        # Update the balance of the credit account.
        balance += sum(round(p[4], 2) for p in month if p[2] == credit)
        # Update the savings.
        saved += round(moved, 2)
        # Keep the month's postings.
        posts += month
    # Turn every posting into a ledger row.
    rows = [
        {
            "txn_id": f"T{person['borrower_id'][1:]}-{number:05d}",
            "account_id": account,
            "counterparty_account_id": other,
            "borrower_id": person["borrower_id"],
            "household_id": person["household_id"],
            "txn_timestamp": day + pd.Timedelta(hours=hour),
            "amount": round(amount, 2),
            "currency": "DKK",
            "txn_type_code": kind,
            "is_internal_transfer": other is not None,
            "channel": "card" if kind == "card_purchase" else "batch",
            "txn_state": "confirmed",
            "fx_rate_to_dkk": 1.0,
        }
        for number, (day, hour, account, other, amount, kind)
        in enumerate(posts)
    ]
    # Choose one card purchase to be reversed.
    purchase = next(r for r in rows if r["txn_type_code"] == "card_purchase")
    # Copy it as the entry that takes it back two hours later.
    reversal = purchase | {
        "txn_id": purchase["txn_id"] + "R",
        "amount": -purchase["amount"],
        "reversal_of": purchase["txn_id"],
        "txn_timestamp": purchase["txn_timestamp"] + pd.Timedelta(hours=2),
    }
    # Copy it as an attempt that the bank refused.
    refused = purchase | {
        "txn_id": purchase["txn_id"] + "X", "txn_state": "rejected",
    }
    # Mark the original as reversed; it still counts in the history.
    purchase["txn_state"] = "reversed"
    # Return all rows, the two special entries last.
    return rows + [reversal, refused]


def default_row(
    fake: Faker, person: dict[str, Any], day: pd.Timestamp
) -> dict[str, Any]:
    """
    Build the DEF row of one defaulting borrower.

    Parameters
    ----------
    fake : Faker
        Seeded Faker for the criterion and the days past due.
    person : dict[str, Any]
        Facts returned by ``make_borrower``.
    day : pd.Timestamp
        Date on which the criterion was met.

    Returns
    -------
    dict[str, Any]
        One default event under criterion 1, 2, 3 or 4 of Section 2.1.
    """
    # Draw the criterion; 90 days past due is the most common.
    code = fake.random_element((1, 1, 1, 1, 2, 3, 4))
    # Return the event.
    return {
        "default_event_id": f"D{person['borrower_id'][1:]}",
        "borrower_id": person["borrower_id"],
        # Bankruptcy concerns the borrower, not one account.
        "account_id": None if code == 4 else person["credit_id"],
        "event_timestamp": day,
        "criterion_code": code,
        # Criterion 1 needs at least 90 days past due.
        "dpd_count": float(fake.random_int(90, 120)) if code == 1 else None,
        # Criterion 3 needs a loss of at least 1 percent.
        "npv_loss_pct": fake.random_int(10, 80) / 10 if code == 3 else None,
        "exposure_amount": person["limit"] + person["principal"],
        "cure_flag": False,
        "criterion_application_source": "institution_applied_DEF",
        "default_event_semantics": "crossing_only",
        "first_default_event_ts": day,
    }
```

The last function of this step puts the seven tables together:

```python
def make_study_tables(seed: int = SEED) -> dict[str, pd.DataFrame]:
    """
    Build the seven synthetic input tables of the study.

    Parameters
    ----------
    seed : int, optional
        Seed of both Faker and NumPy.

    Returns
    -------
    dict[str, pd.DataFrame]
        ``TX``, ``ACC``, ``CLM``, ``BOR``, ``HHD``, ``DEF`` and ``CAL``.

    Raises
    ------
    ValueError
        If the seed is negative.
    """
    # Reject a seed that NumPy cannot use.
    if seed < 0:
        # Name the seed.
        raise ValueError(f"seed must not be negative, got {seed}")
    # Create the Danish Faker.
    fake = Faker("da_DK")
    # Seed this Faker only.
    fake.seed_instance(seed)
    # Create the generator for the amounts.
    rng = np.random.default_rng(seed)
    # Build the calendar over the dates the study needs.
    calendar = make_calendar("2016-01-01", str(EXTRACT_DATE.date()))
    # Keep the banking days.
    open_days = calendar.loc[calendar["is_banking_day"], "calendar_date"]
    # Group them by month.
    grouped = open_days.groupby(open_days.dt.to_period("M"))
    # Turn each month into a list of days.
    months = [list(days) for _, days in grouped]
    # Collect the rows of the other six tables.
    rows: dict[str, list[dict[str, Any]]] = {
        name: [] for name in ("TX", "ACC", "CLM", "BOR", "HHD", "DEF")
    }
    # Build the development borrowers, then the out-of-time borrowers.
    for group, size in N_BORROWERS.items():
        # Remember the household of the previous borrower.
        household = None
        # Visit each borrower.
        for number in range(size):
            # Every fourth borrower joins the previous household.
            joined = household if number % 4 == 3 else None
            # Draw the borrower's facts.
            person = make_borrower(fake, rng, group, joined)
            # Remember the household for the next borrower.
            household = person["household_id"]
            # The records must reach the extract date, so that the last
            # 12-month label window is covered.
            if group == "oot" and number == size - 1:
                # Let the last borrower default on the extract date.
                person["default_date"] = EXTRACT_DATE
            # Keep the full months after origination.
            active = [days for days in months if days[0] > person["origin"]]
            # Loan instalments fall on the first banking day of a quarter.
            due = [days[0] for days in active if days[0].month % 3 == 1]
            # Add the borrower.
            rows["BOR"].append({
                "borrower_id": person["borrower_id"],
                "household_id": person["household_id"],
                "loan_origination_ts": person["origin"],
                "first_product_code": "credit_line",
                "customer_segment": "retail",
            })
            # Add the household membership.
            rows["HHD"].append({
                "household_id": person["household_id"],
                "borrower_id": person["borrower_id"],
                "effective_from": person["origin"],
                "role_in_household": person["role"],
            })
            # Add the accounts.
            rows["ACC"] += account_rows(person)
            # Add the limit events.
            rows["CLM"] += limit_rows(person, due)
            # Add the transactions.
            rows["TX"] += ledger_rows(rng, person, active, due)
            # Add the default, if there is one.
            if person["default_date"] is not None:
                # Record the event.
                rows["DEF"].append(
                    default_row(fake, person, person["default_date"])
                )
    # Pair each table with its declared columns.
    schemas = {
        "TX": TX_COLUMNS, "ACC": ACC_COLUMNS, "CLM": CLM_COLUMNS,
        "BOR": BOR_COLUMNS, "HHD": HHD_COLUMNS, "DEF": DEF_COLUMNS,
    }
    # Convert the six row lists to typed tables.
    tables = {
        name: to_table(rows[name], columns)
        for name, columns in schemas.items()
    }
    # Return the six tables together with the calendar.
    return tables | {"CAL": calendar}


# Build the seven tables.
study_tables = make_study_tables()
# Show the size of each table.
for table_name, table in study_tables.items():
    # Print the name, the rows and the columns.
    print(f"{table_name:>3}: {len(table):>7,} rows, {table.shape[1]} columns")
# Show the first transaction, one column per line.
print(study_tables["TX"].iloc[0].to_string())
```

Output:

```text
 TX: 335,289 rows, 14 columns
ACC:     854 rows, 13 columns
CLM:   2,287 rows, 8 columns
BOR:     380 rows, 6 columns
HHD:     380 rows, 5 columns
DEF:     174 rows, 12 columns
CAL:   3,653 rows, 7 columns
txn_id                          T1399869-00000
account_id                           A14170753
counterparty_account_id                    NaN
borrower_id                           B1399869
household_id                          H8797309
txn_timestamp              2016-03-01 08:00:00
amount                                -6849.37
currency                                   DKK
txn_type_code                     direct_debit
is_internal_transfer                     False
channel                                  batch
txn_state                            confirmed
reversal_of                                NaN
fx_rate_to_dkk                             1.0
```

### **Step 2: Loading the Configuration (`config.yaml`)**

Every setting of the study is stored in `config.yaml`, which is assumed to be in the working directory.

**Methodology:**

1.  **Reading.** Open the file as UTF-8 text.
2.  **Parsing.** Convert it with `yaml.safe_load`, which builds plain Python values and runs no code.
3.  **Checking.** Stop with a clear message if the file is missing, is not valid YAML, or does not hold a dictionary.

```python
# Import the mapping type and the path type used in the signatures.
from collections.abc import Mapping
from pathlib import Path

# Import PyYAML to read the configuration.
import yaml


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    """
    Read the study configuration from a YAML file.

    Parameters
    ----------
    path : str | Path, optional
        Location of the file. The default is the working directory.

    Returns
    -------
    dict[str, Any]
        The configuration, with the 31 blocks of ``STUDY_CONFIG``.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file is not valid YAML or does not hold a mapping.
    """
    # Convert the argument to a path.
    file = Path(path)
    # Stop with a clear message when the file is missing.
    if not file.is_file():
        # Name the full path that was tried.
        raise FileNotFoundError(f"no configuration at {file.resolve()}")
    # Try to read the file.
    try:
        # Parse it with the safe loader, which runs no code.
        loaded = yaml.safe_load(file.read_text(encoding="utf-8"))
    # Catch invalid YAML.
    except yaml.YAMLError as error:
        # Name the file and keep the original error.
        raise ValueError(f"{file} is not valid YAML: {error}") from error
    # Require a mapping at the top level.
    if not isinstance(loaded, dict):
        # Say what was found instead.
        raise ValueError(f"{file} holds a {type(loaded).__name__}")
    # Return the configuration.
    return loaded


# Read config.yaml into the config dictionary.
config = load_config("config.yaml")
# Print the number of blocks.
print("blocks:", len(config))
# Print the cohort windows of Section 2.4.
print("development:", config["cohort_windows"]["development_window_start"],
      "to", config["cohort_windows"]["development_window_end"])
# Print the seed of the random split.
print("split seed:", config["data_splits"]["split_seed"])
```

Output:

```text
blocks: 31
development: 2017-08-31 to 2019-12-31
split seed: 42
```

The table shows some of the original default settings and where the paper states them:

| Setting in `config` | Default | Source |
| --- | --- | --- |
| `target_definition.forward_horizon_months` | 12 | Section 2.4 |
| `cohort_windows.development_window_start` and `development_window_end` | 2017-08-31 and 2019-12-31 | Section 2.4 |
| `cohort_windows.oot_window_start` and `oot_window_end` | 2021-01-31 and 2024-12-31 | Section 2.4 |
| `data_splits.train_n`, `validation_n` and `test_n` | 73,152, 31,352 and 25,285 | Section 4 |
| `data_structure_preprocessing.winsorization_percentiles` | 2nd and 98th | Section 4 |
| `data_splits.split_seed` and `sampling_seed` | 42 and 42 | Not stated in the paper; set here |

### **Step 3: Checking the Inputs and Fitting the Sample Sizes**

The full run took about 23 minutes on a four-core laptop, so it is worth checking the inputs first.

**Methodology:**

1.  **Input checks.** Task 3 checks the columns and types, the links between tables, the permitted codes, the record chains and the calendar. A broken rule raises `DataContractError`. A warning does not stop the pipeline.
2.  **Sample sizes.** The configuration fixes the bank's cohort sizes: 129,789 development and 177,338 out-of-time borrowers. No small sample can match them, so `build_example_config` copies the configuration and replaces the ten settings that depend on the size or the default rate of the data. The original `config` is not changed.

With the bank's own tables, leave out the second step and pass `config` unchanged.

```python
# Import the temporary folder used for the check reports.
from tempfile import TemporaryDirectory


def check_inputs(
    study_config: Mapping[str, Any], tables: Mapping[str, pd.DataFrame]
) -> dict[str, list[str]]:
    """
    Run the pipeline's own input checks (Task 3) on the seven tables.

    Parameters
    ----------
    study_config : Mapping[str, Any]
        The study configuration.
    tables : Mapping[str, pd.DataFrame]
        The seven input tables by name.

    Returns
    -------
    dict[str, list[str]]
        The warnings of each check. A failed check raises instead.

    Raises
    ------
    KeyError
        If a table is missing.
    DataContractError
        If a table breaks the schema, a key, a code list, a record
        chain or a calendar rule.
    """
    # Find any table that was not supplied.
    missing = set(study_config["raw_input_schemas"]) - set(tables)
    # Stop when a table is missing.
    if missing:
        # Name the missing tables.
        raise KeyError(f"missing tables: {sorted(missing)}")
    # List the three checks of Task 3, in their official order.
    checks = {
        "schema": validate_schema_task_3,
        "keys and codes": validate_referential_and_domains_task_3,
        "record chains and calendar": validate_scd2_and_calendar_task_3,
    }
    # Collect the warnings.
    warnings: dict[str, list[str]] = {}
    # Write the check reports to a folder that is deleted afterwards.
    with TemporaryDirectory() as folder:
        # Run each check.
        for name, check in checks.items():
            # A broken rule raises DataContractError here.
            report = check(study_config, tables, folder)
            # Keep the warnings, which do not stop the pipeline.
            warnings[name] = list(report.get("warnings") or [])
    # Return the warnings by check.
    return warnings


# Check the seven tables before the long run.
for check_name, notes in check_inputs(config, study_tables).items():
    # Print the check with its number of warnings.
    print(f"{check_name}: passed, {len(notes)} warning(s)")
# Replace the ten settings that depend on the size of the bank's data.
example_config, example_changes = build_example_config(config, study_tables)
# Print the name and the example value of each replaced setting.
for change in example_changes:
    # Each record also holds the published value, under "published".
    print(change["setting"], "->", change["example"])
```

Output:

```text
schema: passed, 0 warning(s)
keys and codes: passed, 3 warning(s)
record chains and calendar: passed, 3 warning(s)
cohort_windows.dev_cohort_size_expected -> 216
cohort_windows.oot_cohort_size_expected -> 69
cohort_windows.total_cohort_size_expected -> 285
data_splits.train_n -> 122
data_splits.validation_n -> 52
data_splits.test_n -> 42
data_splits.dev_n_from_split_sum -> 216
bootstrap.bootstrap_resample_size_n -> 122
verification_targets.implied_default_rate_development -> ~1.0%-40.0% (invented example data only)
verification_targets.implied_default_rate_oot -> ~1.0%-40.0% (invented example data only)
```

The warnings are expected. These borrowers have fewer transactions and accounts than the bank's and default far more often, and Easter leaves four April months with fewer than the usual 19 banking days.

### **Step 4: Executing the Pipeline (`orchestrate_end_to_end`)**

The function runs Tasks 1 to 27, writes its files under the current folder and returns the results.

**Methodology:**

1.  **A separate folder.** The run gets its own empty folder, `usage_example_run`, so that its files never mix with those of another run.
2.  **One check adapted.** Task 2 compares the three split sizes with the published total. For this run only, it accepts another total if the split sizes add up to it.
3.  **Repeated work reused.** Five matrix functions are called many times with the same arguments. Reusing their results shortens the run and changes no number.
4.  **Clean-up.** The context manager puts the original functions and the working folder back, even if the run fails.

```python
# Import the tools that change the folder and restore changed names.
from collections.abc import Iterator
from contextlib import chdir, contextmanager
from unittest import mock


@contextmanager
def example_run_settings(folder: str | Path) -> Iterator[Path]:
    """
    Prepare one run on synthetic data and undo everything afterwards.

    Parameters
    ----------
    folder : str | Path
        Folder that receives every file of the run.

    Yields
    ------
    Path
        The full path of that folder.

    Raises
    ------
    FileExistsError
        If the folder already holds files of an earlier run.

    Notes
    -----
    Task 2 compares the split sizes with the published total of
    129,789. The wrapper accepts another total only when the split
    sizes add up. The other wrappers reuse repeated matrix results,
    which changes the speed and not the numbers.
    """
    # Resolve the folder.
    target = Path(folder).resolve()
    # Do not mix the files of two runs.
    if target.exists() and any(target.iterdir()):
        # Name the folder.
        raise FileExistsError(f"{target} is not empty")
    # Create the folder.
    target.mkdir(parents=True, exist_ok=True)
    # Wrap the split-size check of Task 2.
    names = {
        "validate_numerical_coherence_task_2": _accept_example_split_sum(
            validate_numerical_coherence_task_2
        ),
    }
    # Wrap the four matrix functions that repeat the same work.
    for function in (
        build_borrower_basis_task_16, compute_roughness_matrix_task_16,
        compute_cross_gram_task_17, _penalty_eigenbasis_task_18,
    ):
        # Keep up to 600 results of each.
        names[function.__name__] = _remember_example_results(function, 600)
    # Wrap NumPy's condition number in the same way.
    condition = _remember_example_results(np.linalg.cond, 20000)
    # Remember the original functions.
    originals = {name: globals()[name] for name in names}
    # Apply the condition-number wrapper and enter the folder.
    with mock.patch.object(np.linalg, "cond", condition), chdir(target):
        try:
            # Apply the other wrappers.
            globals().update(names)
            # Hand the folder to the caller.
            yield target
        finally:
            # Put the original functions back.
            globals().update(originals)


# Run the study in its own folder.
with example_run_settings("usage_example_run") as run_folder:
    # Call the end-to-end function with the seven tables.
    study = orchestrate_end_to_end(
        TX=study_tables["TX"],
        ACC=study_tables["ACC"],
        CLM=study_tables["CLM"],
        BOR=study_tables["BOR"],
        HHD=study_tables["HHD"],
        DEF=study_tables["DEF"],
        CAL=study_tables["CAL"],
        STUDY_CONFIG=example_config,
        overrides=None,
    )
# Print the finished tasks in numerical order.
print("tasks finished:", sorted(study["task_results"]))
# Print where the files are.
print("files:", run_folder.name)
```

The pipeline logs its progress. One logged line is marked `ERROR`: it is Task 2 reporting that 216 is not 129,789, which is the check that item 2 above adapts. Task 26 also logs that the AUC values differ from the paper's, as they must with invented data.

Output (the progress messages are left out):

```text
tasks finished: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]
files: usage_example_run
```

With the bank's own tables, the call needs none of these preparations:

```python
# Run the study on the bank's tables with the published settings.
# bank_tables is a dictionary with the keys TX, ACC, CLM, BOR, HHD, DEF, CAL.
study = orchestrate_end_to_end(**bank_tables, STUDY_CONFIG=config)
```

### **Step 5: Reading the Results**

The function returns a dictionary with three entries:

*   `task_results`: the result of every task, by task number;
*   `context`: the record of the run, with every finished task;
*   `orchestrator_schema`: the description of the run's inputs, order and outputs.

```python
# Read the results by task number.
results = study["task_results"]
# Print the five in-time test metrics of the three models (Table 3).
print(results[24]["metrics"].round(4).to_string(index=False))
# Print the paired DeLong tests with Holm-adjusted p-values (Table 4).
print(results[25]["results"].round(4).to_string(index=False))
# Collect the numbers of the month-end ablation (Table 5).
ablation = {
    name: round(float(results[26][name]), 4)
    for name in ("full_func_AUC", "ablated_AUC", "logistic_AUC")
}
# Print the three AUC values of the ablation.
print(ablation)
# Read the out-of-time metrics that Task 27 saved (Table 6).
oot_metrics = pd.read_parquet(run_folder / "outputs/oot/oot_metrics.parquet")
# Print them.
print(oot_metrics.round(4).to_string())
# Read the out-of-time DeLong tests (Table 7).
oot_tests = pd.read_parquet(run_folder / "outputs/oot/oot_delong.parquet")
# Print them.
print(oot_tests.round(4).to_string(index=False))
```

Output:

```text
     model    AUC  Brier  LogLoss  WeightedLogLoss  FocalLoss
functional 0.9722 0.0516   0.1922           0.5776     0.0238
  logistic 0.8565 0.0732   0.2555           0.7367     0.0328
   xgboost 0.9074 0.1017   0.3326           0.9688     0.0394
         comparison_id  delta_AUC      Z  raw_p_value  adjusted_p_value  rejected_H0
Functional vs Logistic     0.1157 1.3247       0.1853            0.3706        False
 Functional vs XGBoost     0.0648 1.0579       0.2901            0.5802        False
{'full_func_AUC': 0.9722, 'ablated_AUC': 0.9306, 'logistic_AUC': 0.8565}
               AUC   Brier  LogLoss  WeightedLogLoss  FocalLoss
model
functional  0.7325  0.1359   0.4856           1.3787     0.0926
logistic    0.7948  0.1323   0.4481           1.3050     0.0784
xgboost     0.6948  0.1597   0.4978           1.3425     0.0755
            comparison  delta_auc  z_statistic  raw_p_value  adjusted_p_value
Functional vs Logistic    -0.0623      -0.9117       0.3619            0.7238
 Functional vs XGBoost     0.0377       0.5386       0.5901            0.7238
```

The first table holds the in-time test metrics, the second the paired DeLong tests, and the line below them the month-end ablation. The last two tables repeat the metrics and the tests for the out-of-time cohort. A higher AUC is better; for the other four metrics, lower is better.

**How to read these numbers.**

*   **In time.** The functional model has the best value of all five metrics. The test group holds only 6 defaults and 36 other borrowers, which makes 216 pairs, so one pair moves the AUC by about 0.005. Neither DeLong test rejects equal AUCs: the adjusted p-values are 0.3706 and 0.5802.
*   **Ablation.** With month-end values only, the functional model's AUC falls from 0.9722 to 0.9306. That is nine of the 216 pairs, too few to support a conclusion.
*   **Out of time.** The order changes. The logistic model has the highest AUC, 0.7948 against 0.7325 for the functional model, and the functional model is best on none of the five metrics. Again neither test rejects equal AUCs: both adjusted p-values are 0.7238.
*   **What this shows.** The pipeline runs from raw tables to final tests. It is no evidence for or against the paper's findings, because the borrowers are invented. A test that does not reject is also not proof that two models are equal.

### **Summary of the Execution Flow**

1.  **Data generation:** seven synthetic tables are built with the declared columns and types, for 380 invented borrowers.
2.  **Configuration:** `config.yaml` is read into `config`, which equals the notebook's `STUDY_CONFIG`.
3.  **Pre-flight:** Task 3's checks pass, and ten size-dependent settings are fitted to the sample.
4.  **Set-up and validation (Tasks 1 to 4):** the environment and seeds are fixed, the configuration is checked and frozen, and the raw tables are checked and cleaned.
5.  **Cohorts and labels (Tasks 8, 6, 5 and 7, in that order):** the calendar is audited, a month-end $T_{l}$ is drawn for each borrower, defaults in the following 12 months set $Y_{l}$, and the development cohort is split into training, validation and test groups.
6.  **Credit variables (Tasks 9 to 12):** balances and limits are rebuilt for every banking day, and Eqs. (1) to (6) give available funds, utilization, overdraft, gearing and relative overdraft for borrowers and households.
7.  **Time and outliers (Tasks 13 and 14):** Eq. (18) maps banking days to relative time, and values are capped at the training group's 2nd and 98th percentiles.
8.  **Models (Tasks 15 to 21):** the scalar averages of Eq. (19) feed the logistic and XGBoost benchmarks, while spline-smoothed curves feed the functional logistic model of Eq. (7).
9.  **Inference (Tasks 22 and 23):** each coefficient function is tested as a whole and given bootstrap bands.
10. **Evaluation (Tasks 24 to 27):** the three models are compared on the test group with five metrics and paired DeLong tests, the month-end ablation is run, and the frozen models are applied to the out-of-time cohort.
