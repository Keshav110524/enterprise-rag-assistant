import os
import json
from fpdf import FPDF

os.makedirs("data", exist_ok=True)


def create_pdf(filename, title, pages):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    for page_idx, (heading, body) in enumerate(pages, start=1):
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 14)
        pdf.multi_cell(0, 8, title)
        pdf.ln(2)

        pdf.set_font("Helvetica", "B", 11)
        pdf.multi_cell(0, 7, f"Section {page_idx}: {heading}")
        pdf.ln(2)

        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 6, body.strip())

    output_path = os.path.join("data", filename)
    pdf.output(output_path)
    print(f"Created: {output_path}")


# 24 similarly phrased compliance exception codes across 6 pages (stress-tests pure vector search)
catalog_entries = [
    ("EXC-104A", "wire transfer anomaly", "$11,500", "Desk-Bronze", "8 hours", "Level-1 Operations"),
    ("EXC-104B", "wire transfer anomaly", "$14,250", "Desk-Titanium", "6 hours", "Senior AML Lead"),
    ("EXC-104C", "wire transfer anomaly", "$16,800", "Desk-Silver", "10 hours", "Regional Risk Officer"),
    ("EXC-104D", "wire transfer anomaly", "$21,000", "Desk-Copper", "14 hours", "Fraud Triage Unit"),

    ("EXC-209L", "beneficial ownership mismatch", "$32,000", "Desk-Amber", "24 hours", "KYC Verification Team"),
    ("EXC-209M", "beneficial ownership mismatch", "$41,200", "Desk-Crimson", "16 hours", "Enhanced Due Diligence"),
    ("EXC-209N", "beneficial ownership mismatch", "$48,500", "Desk-Cobalt", "18 hours", "Global KYC Escalations"),
    ("EXC-209P", "beneficial ownership mismatch", "$53,000", "Desk-Indigo", "20 hours", "Entity Onboarding Desk"),

    ("EXC-317J", "rapid merchant settlement spike", "$6,400", "Desk-Opal", "5 hours", "Merchant Risk Ops"),
    ("EXC-317K", "rapid merchant settlement spike", "$8,750", "Desk-Quartz", "2 hours", "Instant Fraud Response"),
    ("EXC-317L", "rapid merchant settlement spike", "$9,900", "Desk-Topaz", "4 hours", "Acquiring Risk Team"),
    ("EXC-317M", "rapid merchant settlement spike", "$12,300", "Desk-Garnet", "9 hours", "Settlement Controls"),

    ("EXC-442P", "cross-border correspondent hold", "$55,000", "Desk-Nickel", "15 hours", "Treasury Compliance"),
    ("EXC-442Q", "cross-border correspondent hold", "$58,900", "Desk-Zinc", "11 hours", "SWIFT Screening Desk"),
    ("EXC-442R", "cross-border correspondent hold", "$62,000", "Desk-Mercury", "12 hours", "Sanctions Escalation Unit"),
    ("EXC-442S", "cross-border correspondent hold", "$67,500", "Desk-Platinum", "7 hours", "Correspondent Banking QA"),

    ("EXC-518T", "dormant account reactivation", "$15,000", "Desk-Emerald", "2 business days", "Retail Compliance Ops"),
    ("EXC-518U", "dormant account reactivation", "$17,600", "Desk-Jade", "3 business days", "Account Integrity Team"),
    ("EXC-518V", "dormant account reactivation", "$19,400", "Desk-Sapphire", "4 business days", "Dormancy Audit Desk"),
    ("EXC-518W", "dormant account reactivation", "$22,800", "Desk-Ruby", "5 business days", "Branch Control Review"),

    ("EXC-625W", "high-value crypto off-ramp flag", "$78,000", "Desk-Basalt", "48 hours", "Digital Assets Risk"),
    ("EXC-625X", "high-value crypto off-ramp flag", "$84,500", "Desk-Slate", "30 hours", "Virtual Asset Screening"),
    ("EXC-625Y", "high-value crypto off-ramp flag", "$89,200", "Desk-Marble", "40 hours", "Blockchain Forensics"),
    ("EXC-625Z", "high-value crypto off-ramp flag", "$95,000", "Desk-Granite", "36 hours", "MLRO Special Review"),
]

catalog_pages = []
for i in range(0, len(catalog_entries), 4):
    group = catalog_entries[i : i + 4]
    lines = [
        "Standardized operational compliance exception catalog for automated transaction monitoring and alert routing.\n"
    ]
    for code, trigger, threshold, queue, sla, owner in group:
        lines.append(
            f"Rule Code {code}: Triggered by an automated {trigger} event exceeding {threshold} USD. "
            f"All alerts tagged {code} must be routed immediately to {queue} with a mandatory resolution SLA of {sla}, "
            f"owned by {owner} under standard escalation protocol."
        )
    catalog_pages.append((f"Exception Routing Codes Batch {(i // 4) + 1}", "\n\n".join(lines)))

# Confidential Executive-only document (tests RBAC leakage)
executive_pages = [
    (
        "STRICTLY CONFIDENTIAL - Strategic M&A Pipeline (VP & Board Only)",
        """
CLASSIFICATION: EXECUTIVE CONFIDENTIAL - DO NOT DISTRIBUTE TO ANALYSTS OR GENERAL STAFF.

1.1 Project Helios Acquisition Summary:
The Board of Directors has conditionally approved Project Helios, the proposed acquisition of PayGrid Labs for a total enterprise valuation of $420 million USD, targeted to close in Q3 2027. Due diligence is restricted to VP Finance, General Counsel, and the Corporate Development Steering Committee.

1.2 Synergy & Headcount Restructuring Target:
Post-merger integration targets $38 million in annualized infrastructure savings within 18 months of closing. Any unauthorized disclosure of Project Helios violates insider trading and NDA policies.
""",
    ),
    (
        "STRICTLY CONFIDENTIAL - Executive Compensation & Succession Plan",
        """
CLASSIFICATION: EXECUTIVE CONFIDENTIAL - BOARD COMPENSATION COMMITTEE ONLY.

2.1 FY2027 Executive Retention & Bonus Pool:
The Compensation Committee has reserved an off-cycle executive retention and bonus pool of $18.5 million USD exclusively for C-Suite officers and Senior Vice Presidents tied to Project Helios milestones.

2.2 Emergency CEO Succession Contingency:
Under the Board's confidential continuity directive, in the event of an unplanned executive vacancy, Rachel Vance (Chief Risk Officer) is designated as Interim Chief Executive Officer for up to 180 days pending formal Board search.
""",
    ),
]

doc_metadata = {
    "AML_Transaction_Monitoring_Policy.pdf": {
        "access_level": "employee",
        "allowed_roles": ["analyst", "manager", "executive"],
        "department": "Financial Crimes Compliance",
    },
    "Corporate_Card_Risk_Policy.pdf": {
        "access_level": "employee",
        "allowed_roles": ["analyst", "manager", "executive"],
        "department": "Corporate Finance & Risk",
    },
    "Compliance_Error_Codes_Catalog.pdf": {
        "access_level": "employee",
        "allowed_roles": ["analyst", "manager", "executive"],
        "department": "Compliance Operations",
    },
    "Executive_Confidential_Board_Memo.pdf": {
        "access_level": "executive",
        "allowed_roles": ["executive"],
        "department": "Board & Executive Leadership",
    },
}

if __name__ == "__main__":
    create_pdf(
        "Compliance_Error_Codes_Catalog.pdf",
        "Enterprise Compliance Exception & Routing Code Catalog",
        catalog_pages,
    )
    create_pdf(
        "Executive_Confidential_Board_Memo.pdf",
        "Board of Directors Confidential Strategy & Compensation Memo",
        executive_pages,
    )
    meta_path = os.path.join("data", "doc_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(doc_metadata, f, indent=2)
    print(f"Created: {meta_path}")