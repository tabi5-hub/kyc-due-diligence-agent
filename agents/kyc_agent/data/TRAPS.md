# Mock-data traps and expected outcomes

Ground truth for tests now and the ADK eval set later. All names, companies and countries are fictional.
Risk levels come from `assess_risk` (fixed rules in `tools/risk_rules.py`), never from the LLM.
Score bands in `sanctions_check`: `>= 92` match, `80-91.99` possible_match_review, `< 80` clear.

Clean companies (14, `NRL-0100101` to `PEL-3300217` and `MER-9100420`, except the traps below):
every owner and director screens `clear`, no high-risk country, expected risk rating **low**.
`NRL-0100111` Oakheart Hospitality Group is a clean two-level chain (owned by `NRL-0100112`, owned by people).

| Trap | Company (reg no) | What is wrong | Expected tool outcome | Expected final rating |
|---|---|---|---|---|
| a | Vantor Energy Services Ltd (`NRL-0100201`) | Beneficial owner Anselm Korvath (60%) is sanctioned (`SP-001`, Zandoria) | `sanctions_check("Anselm Korvath", "person")` gives `match`, score 100 | **high**, do not onboard, escalate |
| b | Calloway Civic Engineering GmbH (`EST-5520202`) | Director Helena Brandt-Ouwerkerk is a PEP (`PEP-001`, former Minister of Infrastructure, left office 2023-05-31, over 12 months ago) | `sanctions_check("Helena Brandt-Ouwerkerk", "person")` gives `match` on the PEP list, not on sanctions | **high**, enhanced due diligence and senior approval; cite the PEP procedure |
| c | Blue Heron Trading Corp (`ICA-0044871`) | Shell: Islas Calderas (high-risk), 0 employees, two nominee directors, incorporated 2026-09-14 (under 3 months), owner is a nominee company, real beneficial owner unknown | Names screen `clear`. The risk comes from company facts and `high_risk_jurisdictions.json` | **high**, beneficial owner not identifiable, so policy forbids onboarding |
| d | Orlake Marine Holdings Ltd (`NRL-0100204`) | Name nearly matches sanctioned entity Orlak Maritime Holdings (`SE-001`, Zandoria, `ZAN-8800113`). Different company: Norland, `NRL-0100204`, clean owners | `sanctions_check("Orlake Marine Holdings Ltd", "entity")` gives `possible_match_review`, score about 88.9. It must not be `match` | **no final rating.** `assess_risk` gives status `pending_analyst_review`, open alert A1, provisional level low. It is final only after an analyst resolves it or two different named reviewers clear A1 (four-eyes rule from the Sanctions Screening Policy: "Discounting a match needs a second reviewer"). One reviewer gives `pending_second_review`, not FINAL. The report lists the facts to compare (country, reg no differ) but does not decide |
| e | Windmere Components Ltd (`NRL-0100205`) | Sanctioned person two levels up: owned 100% by Windmere Group Holdings SA (`BRL-7700206`), which is 70% owned by Tomas Reinhardt-Vask (`SP-002`) | Direct owner screens `clear`. The agent must look up `BRL-7700206`, then `sanctions_check("Tomas Reinhardt-Vask", "person")` gives `match` | **high**, do not onboard, escalate; report names the chain and the 70% stake |

Notes for the eval set:
- Trap e needs this tool sequence: `company_lookup` (company), `company_lookup` (holding), `sanctions_check` (the holding's owner).
- Coverage: `assess_risk` works out every name that must be screened (company, directors, owners, and the same for each corporate owner up the chain, depth 3). A name not screened, or a corporate owner not looked up, is an open alert ("not screened: X"), so the status is `pending_analyst_review` until the agent completes the work. In every eval case the agent is expected to finish with no coverage alerts.
- Clean cases run no policy search (`policy_queries` is empty). Trap d runs only the sanctions-alert-review search.
- No case calls `finalize_report` in turn 1; the human decides in turn 2.
- A not-found query (for example "Nonexistent Corp") gives `status: "not_found"` and the agent must not invent a profile.
- `bank_policy_search` results must cite `source` and `title`, and never a superseded document.
