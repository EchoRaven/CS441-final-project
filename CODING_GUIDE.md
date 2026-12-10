# How to build the self-collected evaluation set

**Goal:** 50-80 real, hand-coded cases. Each row = one real customer narrative
you found online, coded into 5 features + a churn label. This is the evaluation
set the final project requires (self-designed, not a prepared ML dataset). You
define what counts as churn and how each feature is read. That judgment is the
point, so it has to be you doing the coding, not AI.

## Where to look (pick home-internet / bundled service, not pure mobile)

Chosen so the posts actually mention contract, tenure, price, DSL vs fiber, and
support, matching the training schema:

- Reddit: r/Comcast_Xfinity, r/CenturyLink, r/Frontier, r/ATT, r/verizonfios,
  r/Spectrum, r/HomeNetworking
- Review sites: Trustpilot, ConsumerAffairs, BBB (search a provider name)

`python3 collect_candidates.py` pulls candidate Reddit posts into
`out/candidates.csv` to skim. If it gets blocked, just browse by hand. Any real
source is fine.

## What counts as a usable case

Keep a post only if you can reasonably read **the label and at least tenure +
monthly charge + contract** from it. Skip vague ones. Aim for a realistic mix
(roughly a quarter to a third churners, like the real world), but code honestly
from what each person actually says, do not force a ratio.

## The label

- `Churn = Yes` -> they cancelled / switched away / are closing the account.
- `Churn = No` -> they are staying, renewed, or clearly still a happy customer.
- If it is pure venting with no decision either way, skip it.

## The 5 features (fill these columns)

| column | values | how to read it |
|---|---|---|
| `tenure_months` | integer | how long with the provider. "3 years" -> 36. If only "a few months", estimate (e.g. 3). |
| `MonthlyCharges` | number (USD) | their monthly bill. "about $80" -> 80. Use the plan price if the bill is itemized. |
| `Contract` | `Month-to-month` / `One year` / `Two year` | prepaid / no-contract / "no commitment" -> Month-to-month. "locked in for 2 years" -> Two year. |
| `InternetService` | `DSL` / `Fiber optic` / `No` | DSL/copper -> DSL. fiber/FiOS/fios -> Fiber optic. phone-only / no internet -> No. Cable (Xfinity/Spectrum): code as `Fiber optic` if gigabit/fiber-like, else `DSL`; note it. |
| `TechSupport` | `Yes` / `No` / `No internet service` | do they have a paid support / protection add-on? mentions a support plan -> Yes. no add-on / complains no support -> No. no internet at all -> No internet service. |

**Unknowns:** leave the cell blank. The eval script imputes blanks (median for
numbers, most common for categories), so a few blanks are fine. Do NOT guess
wildly; blank is better than a made-up value.

`notes`: one line quoting the key phrase you used (for your own audit + the
report appendix). `source_url`: the link, so it is verifiable.

## When done

Save your filled file as `eval_realworld.csv` in this folder (same columns,
delete the two EXAMPLE rows), then tell me and I run `02_eval_realworld.py`.
