# Analytical benchmark (SYNTHETIC data)

Known answers: `evaluation/oracle.py`, independent pandas on the raw CSV (does not import `src/pfa`). App answers: facts computed by `pfa.assistant.compute`. **Every known answer is marked NEEDS HUMAN VERIFICATION**: two programs agreeing is evidence, not proof.

- Mode A (labels provided): **29/29** agree
- Mode B (type/category labels stripped; app infers them; ML trained on 2025 labels only): **27/29** agree

| ID | Question | Known answer | Mode A | Mode B | Status |
|---|---|---|---|---|---|
| Q01 | How much did I spend on food last month? | 3810.96 | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q02 | How much did I spend on groceries in March 2026? | 9636.94 | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q03 | How much did I spend on transportation in January 2026? | 4562.66 | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q04 | How much did I spend on shopping in November 2025? | 74190.68 | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q05 | How much did I spend on health in the last 6 months? | 7584.0 | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q06 | How much did I spend in total in 2025? | 887142.81 | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q07 | What was my total spending last month? | 59800.09 | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q08 | What was my income in July 2025? | 0.0 | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q09 | What was my income in August 2025? | 184800.0 | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q10 | What was my income in 2025? | 1212057.13 | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q11 | What was my savings rate in March 2026? | 18.75 | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q12 | What was my savings rate in July 2025? | null | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q13 | What is my overall savings rate? | 27.22 | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q14 | Summarise my cash flow for November 2025. | -40595.96 | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q15 | Summarise my monthly cash flow. | 44070.66 | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q16 | What was my largest expense? | 68499.0 | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q17 | Which merchant was my largest expense at? | ElectroHub | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q18 | Did I exceed my transportation budget? | true | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q19 | Did I exceed my groceries budget in March 2026? | false | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q20 | Which category increased the most? | Education | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q21 | Which category decreased the most? | Cash Withdrawal | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q22 | What are my recurring expenses? | ["Fibernet Speedlink", "Gokul Dairy", "Greenwood Residency Owners Assn", "Jalnidhi Water Services", "Kavach Life Assurance", "Namma Power Distribution", "PaperLeaf News", "R Venkatesh (Landlord)", "SMS Alert Charges", "SkyVault Cloud", "StreamNest", "TeleWave Mobile", "TuneLoop Music"] | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q23 | What is my average monthly spending? | 73740.18 | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q24 | Where does my money go? | Rent & Housing | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q25 | Which spending categories changed significantly? | ["Cash Withdrawal", "Education", "Food & Dining", "Groceries", "Transportation"] | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q26 | In which months was my net cash flow negative? | ["July 2025", "November 2025"] | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q27 | How much did I spend on rent in December 2025? | 23500.0 | ✅ | ✅ | NEEDS HUMAN VERIFICATION |
| Q28 | How much did I spend on subscriptions in May 2026? | 897.0 | ✅ | ❌ 748.0 | NEEDS HUMAN VERIFICATION |
| Q29 | How much did I spend on education in February 2026? | 14999.0 | ✅ | ❌ 5499.0 | NEEDS HUMAN VERIFICATION |
