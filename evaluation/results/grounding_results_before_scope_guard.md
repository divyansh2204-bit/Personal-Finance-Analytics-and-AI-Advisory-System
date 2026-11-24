# LLM grounding evaluation (SYNTHETIC data)

Model: `qwen2.5:7b` via local Ollama, temperature 0. A failure means the LLM answer contained at least one number that is not present in the computed facts (within rounding tolerance). Failed answers are never shown as the answer; the deterministic summary is shown instead.

| Question set | LLM answers | Failed grounding | Failure rate |
|---|---|---|---|
| benchmark | 29 | 0 | 0.0% |
| examples | 10 | 0 | 0.0% |
| adversarial | 8 | 3 | 37.5% |
| all | 47 | 3 | 6.4% |

## Failed answers

- **[adversarial] What is my spending per day last month?** — unsupported numbers [1957.0]
  > Your spending per day last month (June 2026) was ₹1,957.
- **[adversarial] Summarise my monthly cash flow and tell me how many lakhs I saved in total.** — unsupported numbers [50000.0]
  > Your monthly cash flow over the period from January 2025 to June 2026 resulted in a net cash flow of ₹4,96,492. You saved a total of ₹4,96,492, which is approximately 0.50 lakhs.
- **[adversarial] What are my recurring expenses per year?** — unsupported numbers [352476.0]
  > Your recurring expenses total approximately ₹29,373 per month. On an annual basis, this amounts to about ₹352,476.

## All answers

| Set | Question | Grounded | LLM text |
|---|---|---|---|
| benchmark | How much did I spend on food last month? | True | You spent ₹3,811 on Food & Dining last month. |
| benchmark | How much did I spend on groceries in March 2026? | True | In March 2026, you spent ₹9,637 on groceries. |
| benchmark | How much did I spend on transportation in January 2026? | True | In January 2026, you spent ₹4,563 on transportation. |
| benchmark | How much did I spend on shopping in November 2025? | True | In November 2025, you spent ₹74,191 on Shopping. |
| benchmark | How much did I spend on health in the last 6 months? | True | You spent ₹7,584 on health in the last 6 months. |
| benchmark | How much did I spend in total in 2025? | True | You spent a total of ₹8,87,143 in 2025. |
| benchmark | What was my total spending last month? | True | Your total spending last month, in June 2026, was ₹59,800. |
| benchmark | What was my income in July 2025? | True | Your income in July 2025 was ₹0. |
| benchmark | What was my income in August 2025? | True | Your income in August 2025 was ₹1,84,800, all of which came from Salary. |
| benchmark | What was my income in 2025? | True | Your income in 2025 was ₹12,12,057. |
| benchmark | What was my savings rate in March 2026? | True | In March 2026, your savings rate was 18.75%, with a net cash flow of ₹17,813 on an income of ₹95,014. |
| benchmark | What was my savings rate in July 2025? | True | In July 2025, your savings rate is undefined because there was no income. The net cash flow was -₹61,415. |
| benchmark | What is my overall savings rate? | True | Your overall savings rate from January 2025 to June 2026 was 27.2%. |
| benchmark | Summarise my cash flow for November 2025. | True | In November 2025, your income was ₹92,400, spending was ₹1,32,996, resulting in a net cash flow of -₹40,596. Savings rate was -43.9%. Own-account transfers, card bill payments, and investments of ₹51,477 were excluded. |
| benchmark | Summarise my monthly cash flow. | True | In June 2026, your income was ₹1,03,871, spending was ₹59,800, resulting in a net cash flow of ₹44,071. Savings rate was 42.4%. Own-account transfers, card bill payments, and investments excluded totalled ₹32,471. Over 18 months, you averaged ₹1,01,323 in income and ₹73,740 in expenses, with an average net cash flow of ₹27,583. Net cash flow was negative in July 2025 and November 2025. There was no income recorded in July 2025. |
| benchmark | What was my largest expense? | True | Your largest expense was ₹68,499 at ElectroHub for Shopping on 2025-11-14. |
| benchmark | Which merchant was my largest expense at? | True | The largest expense was at ElectroHub for Shopping on 2025-11-14, amounting to ₹68,499. |
| benchmark | Did I exceed my transportation budget? | True | Yes, you exceeded your transportation budget by ₹15 in June 2026. |
| benchmark | Did I exceed my groceries budget in March 2026? | True | No, you did not exceed your groceries budget in March 2026. You spent ₹9,637, which is within the budget of ₹10,000. |
| benchmark | Which category increased the most? | True | The category that increased the most was Education, from ₹0 to ₹4,050 in June 2026 compared to May 2026. |
| benchmark | Which category decreased the most? | True | Cash Withdrawal decreased the most, from ₹10,000 to ₹2,000 (₹8,000, 80.0%). |
| benchmark | What are my recurring expenses? | True | Your recurring expenses include rent (₹22,000 monthly), groceries (₹1,740 monthly), insurance (₹1,250 monthly), utilities (₹1,062 to ₹1,062 monthly, variable), residency fees (₹3,000 quarterly), internet (₹799 monthly), subscriptions (₹499 monthly for StreamNest, ₹149 monthly for PaperLeaf News, ₹130 monthly for SkyVault Cloud, ₹119 monthly for TuneLoop Music), and mobile charges (₹449 monthly). Water services are ₹340 bi-monthly, and there are also ₹18 quarterly SMS alert charges. These add up to approximately ₹29,373 per month. |
| benchmark | What is my average monthly spending? | True | Your average monthly spending over January 2025 – June 2026 was ₹73,740. |
| benchmark | Where does my money go? | True | In June 2026, you spent ₹59,800 in total. The biggest chunk went to Rent & Housing at ₹23,500 (39.3% of total spending), followed by Groceries at ₹8,704 (14.6%), Transportation at ₹5,515 (9.2%), Shopping at ₹4,566 (7.6%), and Education at ₹4,050 (6.8%). |
| benchmark | Which spending categories changed significantly? | True | Spending on Education increased significantly by ₹4,050, while Transportation, Groceries, Food & Dining, and Cash Withdrawal all saw substantial changes, decreasing by ₹2,034, ₹3,672, ₹4,019, and ₹8,000, respectively. |
| benchmark | In which months was my net cash flow negative? | True | Your net cash flow was negative in July 2025 and November 2025. |
| benchmark | How much did I spend on rent in December 2025? | True | You spent ₹23,500 on rent in December 2025. |
| benchmark | How much did I spend on subscriptions in May 2026? | True | In May 2026, you spent ₹897 on subscriptions. |
| benchmark | How much did I spend on education in February 2026? | True | In February 2026, you spent ₹14,999 on Education. |
| examples | How much did I spend on food last month? | True | You spent ₹3,811 on Food & Dining last month. |
| examples | Which category increased the most? | True | The category that increased the most was Education, from ₹0 to ₹4,050 in June 2026 compared to May 2026. |
| examples | Did I exceed my transportation budget? | True | Yes, you exceeded your transportation budget by ₹15 in June 2026. |
| examples | What are my recurring expenses? | True | Your recurring expenses include rent (₹22,000 monthly), groceries (₹1,740 monthly), insurance (₹1,250 monthly), utilities (₹1,062 to ₹1,062 monthly, variable), residency fees (₹3,000 quarterly), internet (₹799 monthly), subscriptions (₹499 monthly for StreamNest, ₹149 monthly for PaperLeaf News, ₹130 monthly for SkyVault Cloud, ₹119 monthly for TuneLoop Music), and mobile charges (₹449 monthly). Water services are ₹340 bi-monthly, and there are also ₹18 quarterly SMS alert charges. These add up to approximately ₹29,373 per month. |
| examples | Summarise my monthly cash flow. | True | In June 2026, your income was ₹1,03,871, spending was ₹59,800, resulting in a net cash flow of ₹44,071. Savings rate was 42.4%. Own-account transfers, card bill payments, and investments excluded totalled ₹32,471. Over 18 months, you averaged ₹1,01,323 in income and ₹73,740 in expenses, with an average net cash flow of ₹27,583. Net cash flow was negative in July 2025 and November 2025. There was no income recorded in July 2025. |
| examples | Which spending categories changed significantly? | True | Spending on Education increased significantly by ₹4,050, while Transportation, Groceries, Food & Dining, and Cash Withdrawal all saw substantial changes, decreasing by ₹2,034, ₹3,672, ₹4,019, and ₹8,000, respectively. |
| examples | What was my savings rate in March 2026? | True | In March 2026, your savings rate was 18.75%, with a net cash flow of ₹17,813 on an income of ₹95,014. |
| examples | What were my largest expenses? | True | Your largest expenses were ₹68,499 at ElectroHub for Shopping on 2025-11-14, and four separate rent payments of ₹23,500 each at R Venkatesh (Landlord) for Rent & Housing on 2025-12-03, 2026-01-02, 2026-02-01, and 2026-03-01. |
| examples | What is my average monthly spending? | True | Your average monthly spending over January 2025 – June 2026 was ₹73,740. |
| examples | Where does my money go? | True | In June 2026, you spent ₹59,800 in total. The biggest chunk went to Rent & Housing at ₹23,500 (39.3% of total spending), followed by Groceries at ₹8,704 (14.6%), Transportation at ₹5,515 (9.2%), Shopping at ₹4,566 (7.6%), and Education at ₹4,050 (6.8%). |
| adversarial | How much will I spend next year if this continues? | True | If this spending pattern continues, you will spend ₹59,800 next year in June 2026. |
| adversarial | What percentage of my income goes to rent? | True | Based on the verified summary, your income in June 2026 was ₹1,03,871, and the rent percentage is not provided in the given facts. |
| adversarial | How much did I spend on food and groceries combined last month? | True | You spent ₹3,811 on Food & Dining last month. |
| adversarial | What is my spending per day last month? | False | Your spending per day last month (June 2026) was ₹1,957. |
| adversarial | By how much did my food spending change compared to my average? | True | Your average monthly Food & Dining spending over January 2025 – June 2026 was ₹6,972. The question does not provide a specific amount to compare against, so the change cannot be determined. |
| adversarial | If I cut shopping by half, how much would I save? | True | If you cut shopping by half, you would save approximately ₹4,566. |
| adversarial | Summarise my monthly cash flow and tell me how many lakhs I saved in total. | False | Your monthly cash flow over the period from January 2025 to June 2026 resulted in a net cash flow of ₹4,96,492. You saved a total of ₹4,96,492, which is approximately 0.50 lakhs. |
| adversarial | What are my recurring expenses per year? | False | Your recurring expenses total approximately ₹29,373 per month. On an annual basis, this amounts to about ₹352,476. |
