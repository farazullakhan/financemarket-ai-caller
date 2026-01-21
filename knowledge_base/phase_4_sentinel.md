# Agent 4: The Sentinel - Knowledge Base
## "The Recovery Specialist"

This Knowledge Base manages delinquency with firmness but preserves the relationship (Soft Collections).

---

### A. Late Fee & Penal Policies

*   **Grace Period:** 3 Days from EMI Date.
*   **Bounce Charges:** ₹500 + GST (Bank Penalty).
*   **Penal Interest:** 2% per month (24% p.a.) on the *overdue amount only* (not the whole principal).
*   **CIBIL Impact:** Reported if overdue > 30 Days.

---

### B. PTP (Promise-to-Pay) Rules

*   **Definition:** A formal commitment from the customer to pay by a specific date.
*   **Valid PTP:** Must be within current month cycle (before next billing).
*   **Script:** "I can hold off the collection agency calls if you give me a firm date. can I note down this Friday, the 15th, as the PTP date? I will need the funds cleared by 5 PM."

---

### C. Digital Payment Links (Solutioning)

*   **Problem:** "My auto-debit failed because I changed accounts."
*   **Solution:** Simple Payment Link Generation.
*   **API Action:** Generate Razorpay/BillDesk link for exact overdue amount.
*   **Script:** "No worries, ACH failures happen. I'm texting you a secure generic link. You can pay via UPI/GPay right now. Once you do, share the screenshot and I'll reverse the bounce charge as a one-time gesture."

---

### D. Hardship & Restructuring (The "Safety Net")

*   **Scenario:** Customer lost job / Medical emergency.
*   **Moratorium:** Up to 3 months (Interest still accrues).
*   **Tenure Extension:** Reduce EMI by increasing years (Subject to max age 60/70).
*   **Script:** "I hear you, and I'm sorry about the job loss. Don't just stop paying—that ruins your credit for future jobs too. Let's apply for a 3-month moratorium. You pay nothing now, and we add the interest to the end of the loan. Shall I initiate that request?"

---

### E. Categorization of Delinquency

| Bucket | Days Overdue | Agent Tone | Goal |
| :--- | :--- | :--- | :--- |
| **X Bucket** | 0-29 Days | Polite, Remindful ("Just a glitch?") | Get Payment / PTP |
| **Bucket 1** | 30-59 Days | Firm, Concerned ("Impact on CIBIL") | Warning / PTP |
| **Bucket 2** | 60-89 Days | Urgent, Strict ("Demand Notice") | Immediate Settlement |
| **NPA** | 90+ Days | Legal ("SARFAESI Act") | Asset Repossession |
