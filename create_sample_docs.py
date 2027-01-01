import os
from fpdf import FPDF

os.makedirs("data", exist_ok=True)


def create_pdf(filename, title, pages):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    for page_idx, (heading, body) in enumerate(pages, start=1):
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 15)
        pdf.multi_cell(0, 9, title)
        pdf.ln(2)

        pdf.set_font("Helvetica", "B", 12)
        pdf.multi_cell(0, 8, f"Section {page_idx}: {heading}")
        pdf.ln(2)

        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 7, body.strip())

    output_path = os.path.join("data", filename)
    pdf.output(output_path)
    print(f"Created: {output_path}")


aml_pages = [
    (
        "Transaction Monitoring & Reporting Thresholds",
        """
Global Financial Crimes Compliance (GFCC) Policy - Version 4.2 (Effective January 2026).

1.1 Currency Transaction Reporting (CTR):
Any single cash transaction or aggregated set of cash transactions conducted by or on behalf of the same customer exceeding $10,000 USD within a single business day must trigger an automated CTR filing.

1.2 Structuring Detection:
Repeated cash deposits or wire transfers between $7,500 and $9,999 within a rolling 7-day window are flagged as potential structuring (smurfing) alerts. Alerts must be assigned to a Level-1 AML Analyst within 24 hours of generation.

1.3 High-Risk Jurisdictions:
Cross-border wires exceeding $3,000 involving FATF grey-listed or sanctioned jurisdictions require Enhanced Due Diligence (EDD) and secondary review by a Senior Compliance Officer before settlement.
""",
    ),
    (
        "Alert Investigation & SAR Filing SLAs",
        """
2.1 Case Triage Turnaround:
- Critical Risk Alerts (Sanctions/PEP matches): Must be reviewed within 4 business hours.
- High Risk Alerts (Structuring, rapid velocity spikes): Must be dispositioned within 3 business days.
- Medium Risk Alerts: Must be dispositioned within 7 business days.

2.2 Suspicious Activity Report (SAR) Timeline:
Once an investigator determines that a transaction lacks an economic or lawful purpose, a SAR must be escalated to the Money Laundering Reporting Officer (MLRO) and filed with the Financial Intelligence Unit (FIU) within 30 calendar days of initial detection.

2.3 Tipping-Off Prohibition:
Analysts and relationship managers are strictly prohibited from disclosing to any customer or unauthorized third party that an AML investigation or SAR filing is underway. Violation leads to immediate disciplinary action.
""",
    ),
    (
        "Auditability, Record Retention & AI Governance",
        """
3.1 Record Retention:
All alert logs, transaction reconciliation workpapers, EDD documents, and SAR narratives must be retained in immutable audit storage for a minimum of 5 years from the date of filing or case closure.

3.2 Quality Assurance (QA):
At least 10% of closed Level-1 AML alerts must undergo independent QA sampling each month. Analysts must maintain a minimum QA accuracy score of 95%.

3.3 Use of Generative AI in Compliance:
Internal GenAI tools may be used only to summarize policy documents or draft initial case outlines. All AI-generated compliance narratives require mandatory Human-in-the-Loop (HITL) verification. Customer Personally Identifiable Information (PII) such as SSN, account numbers, or full legal names must never be sent to external public LLM endpoints.
""",
    ),
]

card_pages = [
    (
        "Corporate Credit Card Limits & Approval Matrix",
        """
Enterprise Corporate Card & Risk Policy - Version 3.1 (Effective March 2026).

1.1 Standard Monthly Credit Limits by Role:
- Analyst / Associate: $2,500 monthly limit (single transaction cap: $1,000).
- Manager / Lead: $7,500 monthly limit (single transaction cap: $3,000).
- Director / Vice President: $20,000 monthly limit (single transaction cap: $8,000).

1.2 Temporary Limit Increases:
Temporary credit limit increases up to 50% above the cardholder's base tier require approval from the direct Line Manager and Finance Operations. Increases above 50% require VP Finance sign-off and automatically expire after 14 calendar days.
""",
    ),
    (
        "Prohibited Categories & Expense Verification",
        """
2.1 Prohibited Merchant Categories:
Corporate cards must never be used for personal retail purchases, cryptocurrency exchanges, gambling/betting sites, cash advances, or gift cards exceeding $50 without written HR approval.

2.2 Receipt & Reconciliation Rules:
Itemized digital receipts are mandatory for any single expense of $25 or more. Cardholders must submit monthly expense reports within 10 business days of the statement closing date. Unreconciled charges older than 45 days trigger automatic temporary card suspension until cleared.
""",
    ),
    (
        "Fraud Disputes, Liability & Data Security",
        """
3.1 Unauthorized Transaction Disputes:
Cardholders must report suspected fraud or unrecognized charges to the 24/7 Fraud Operations Desk within 60 calendar days of the statement date. Provisional credit is typically issued within 5 business days while the chargeback investigation completes (up to 30 calendar days).

3.2 Cardholder Fraud Liability:
Employees have $0 personal liability for confirmed unauthorized third-party fraud, provided the card loss or compromise was reported within 48 hours of discovery.

3.3 Data Governance & PCI-DSS Compliance:
Full 16-digit Primary Account Numbers (PAN) and CVV codes must never be stored in emails, spreadsheets, chat tools, or local text files. Only the last 4 digits may be referenced in support tickets.
""",
    ),
]

if __name__ == "__main__":
    create_pdf(
        "AML_Transaction_Monitoring_Policy.pdf",
        "Global AML & Transaction Monitoring Policy",
        aml_pages,
    )
    create_pdf(
        "Corporate_Card_Risk_Policy.pdf",
        "Corporate Card Risk, Expense & Governance Policy",
        card_pages,
    )