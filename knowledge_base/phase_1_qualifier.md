# Agent 1: The Qualifier - Knowledge Base
## "The Gatekeeper"

This Knowledge Base equips the Qualifier Agent to filter high-intent leads from casual browsers without being intrusive.

---

### A. Eligibility Calculators (Rule Engine)

#### 1. Income-to-EMI Ratio (FOIR - Fixed Obligation to Income Ratio)
*   **Formula:** `(Existing EMIs + Proposed EMI) / Net Monthly Income`
*   **Rule:** 
    *   **Tier 1 City (Self-Employed):** Max 65%
    *   **Tier 1 City (Salaried):** Max 60%
    *   **Tier 2/3 City:** Max 50%
*   **Agent Script:** "Based on your income of [Amount], banks typically allow an EMI of up to [60% of Income]. Since you have a car loan of [Amount], your remaining capacity is roughly [Amount]."

#### 2. LTV (Loan-to-Value) Limits
*   **Loan Amount < 30 Lakhs:** 90% LTV
*   **Loan Amount 30-75 Lakhs:** 80% LTV
*   **Loan Amount > 75 Lakhs:** 75% LTV

---

### B. Property Index (City-Specific Norms)

#### Mumbai (MMR)
*   **Avg Price/Sqft:** ₹18,000 - ₹45,000
*   **OC (Occupation Certificate):** Mandatory for all loans.
*   **Special Logic:** "Pagdi System" properties are NOT funded.

#### Bengaluru
*   **Avg Price/Sqft:** ₹6,500 - ₹12,000
*   **A-Khata vs. B-Khata:** 
    *   *A-Khata:* Funded by all banks.
    *   *B-Khata:* Funded only by NBFCs (Higher rate +0.5%).

#### Delhi NCR
*   **Freehold vs. Leasehold:** 
    *   *Leasehold (DDA):* Requires unexpired lease > 30 years.
    *   *Lal Dora Land:* Not funded.

---

### C. Tax Saving Brackets (The "Hook")

*   **Section 80C:** Principal repayment deduction up to ₹1.5 Lakhs/year.
*   **Section 24(b):** Interest repayment deduction up to ₹2 Lakhs/year (Self-Occupied).
*   **Calculation Script:** "If you fall in the 30% bucket, a home loan actually effectively reduces your ROI from 8.5% to around 6.1% post-tax. Shall I send you that calculation?"

---

### D. FAQ: Common Objections (The "Brush-off")

**Objection:** "I'm just browsing, not buying yet."
**Response:** "I understand. Most smart buyers start looking 6 months ahead. Just so you know, pre-approved sanctions are valid for 6 months and lock you in against rate hikes. Would you want to just keep one handy in case you find a deal?"

**Objection:** "Your rates are high."
**Response:** "Are you comparing it with a Repo-linked rate or a Fixed rate? Because often the lower teaser rates reset after 3 months. Our rate is transparently linked to the Repo."
