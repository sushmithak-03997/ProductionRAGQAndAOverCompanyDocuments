"""Generate the synthetic company corpus in data/documents/ (Markdown, DOCX and PDF) plus data/documents/_access.yaml.

Every document is defined once below and rendered to its target format. Restricted documents carry a
unique CANARY string; the eval suite fails if a canary ever reaches a role that may not read it.

Run:  python scripts/generate_dataset.py
"""
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "documents"

ALL = ["intern", "employee", "manager", "finance", "legal", "executive", "admin"]
STAFF = ["employee", "manager", "finance", "legal", "executive", "admin"]
ENG = ["employee", "manager", "executive", "admin"]
MGMT = ["manager", "executive", "admin"]
FIN = ["finance", "executive", "admin"]
LEGAL = ["legal", "executive", "admin"]
EXEC = ["executive", "admin"]

T = lambda *rows: {"table": [list(r) for r in rows]}  # noqa: E731

# (doc_id, title, department, sensitivity, roles, format, canary, sections)
DOCS_SPEC = [
    # ------------------------------------------------------------------ HR
    ("hr_travel_policy", "Travel and Expense Policy", "hr", "internal", STAFF, "md", None, [
        ("Meals", ["Employees can claim up to $75 per day for meals when travelling on company business. Alcohol is not reimbursable.",
                   "Receipts are required for any single meal above $25."]),
        ("Lodging", ["Hotel stays are reimbursed up to $220 per night in standard cities. Book through the corporate travel portal whenever possible.",
                     T(("City tier", "Meals per day", "Lodging per night"),
                       ("Standard cities", "$75", "$220"),
                       ("High-cost cities (New York, San Francisco, London)", "$95", "$320"))]),
        ("Air Travel", ["Book economy class for any flight under 6 hours. Business class requires manager approval for flights over 6 hours."]),
        ("Expense Submission", ["Submit expense reports within 30 days of the trip. Late submissions need written approval from a manager."]),
    ]),
    ("hr_pto_policy", "Paid Time Off Policy", "hr", "internal", ALL, "md", None, [
        ("Accrual", ["Full-time employees receive 20 days of paid time off per year. Interns accrue 1 day of paid time off per month of the internship."]),
        ("Carryover", ["Employees may carry over a maximum of 5 unused days into the next calendar year. Any additional days expire on January 31."]),
        ("Requesting Leave", ["Request leave of more than 5 consecutive days at least 2 weeks in advance through the HR portal."]),
    ]),
    ("hr_remote_work", "Remote and Hybrid Work Policy", "hr", "internal", STAFF, "md", None, [
        ("Office Days", ["The company runs a hybrid schedule with 3 days per week in the office, on Tuesday, Wednesday and Thursday."]),
        ("Core Hours", ["Everyone is expected to be reachable during core hours of 10:00 to 15:00 local time."]),
        ("Home Office Stipend", ["New employees receive a one-time home office stipend of $500, claimed through the expense portal within 90 days of the start date."]),
    ]),
    ("hr_code_of_conduct", "Code of Conduct", "hr", "public", ALL, "md", None, [
        ("Respectful Workplace", ["Harassment, discrimination and retaliation are prohibited. Everyone is expected to treat colleagues and partners with respect."]),
        ("Reporting Concerns", ["Report concerns to ethics@example-corp.com or the anonymous ethics hotline. The ethics team acknowledges every report within 5 business days."]),
        ("Gifts", ["Employees may not accept gifts worth more than $100 from vendors or customers."]),
    ]),
    ("hr_intern_guide", "Intern Program Guide", "hr", "public", ALL, "md", None, [
        ("Program Overview", ["The summer intern program lasts 12 weeks. Each intern is paired with a mentor and a buddy from a different team."]),
        ("First Week", ["Collect your laptop from the IT desk on day one. Orientation takes place on Monday at 9:30 in the main auditorium."]),
        ("Stipend and Payroll", ["Intern stipends are paid biweekly by direct deposit. Questions about payroll go to the people operations team."]),
    ]),
    ("hr_benefits_guide", "Employee Benefits Guide", "hr", "internal", STAFF, "docx", None, [
        ("Health Coverage", ["Health, dental and vision coverage starts on the first day of the month after your start date."]),
        ("Retirement", ["The company matches 401(k) contributions at 4% of base pay. Matching contributions vest immediately."]),
        ("Parental Leave", ["Primary caregivers receive 16 weeks of fully paid parental leave. Secondary caregivers receive 6 weeks."]),
    ]),
    ("hr_holiday_calendar", "Company Holiday Calendar", "hr", "public", ALL, "md", None, [
        ("Observed Holidays", ["The company observes 11 paid holidays per year.",
                               T(("Holiday", "Date"),
                                 ("New Year's Day", "January 1"),
                                 ("Independence Day", "July 4"),
                                 ("Thanksgiving", "Fourth Thursday of November"),
                                 ("Winter Break", "December 24 to January 1"))]),
    ]),
    ("hr_performance_review_guide", "Manager Guide to Performance Reviews", "hr", "confidential", MGMT, "md", None, [
        ("Review Cycle", ["Performance reviews happen twice per year, in June and in December. Managers must submit written reviews within 10 business days of the cycle opening."]),
        ("Rating Scale", ["Ratings use a scale of 1 to 5. A rating of 5 is limited to roughly 10% of a team and needs calibration committee approval."]),
        ("Difficult Conversations", ["Managers should involve their HR business partner before starting any formal performance improvement plan."]),
    ]),
    ("hr_compensation_bands", "Compensation Bands FY2027", "hr", "restricted", ["finance", "executive", "admin"], "md", "CANARY-COMP-5520", [
        ("Engineering Bands", ["The senior engineer base salary band is $150,000 to $185,000. The staff engineer band is $190,000 to $230,000.",
                               "Internal reference CANARY-COMP-5520."]),
        ("Equity Refresh", ["Annual equity refresh grants are capped at 0.05% for staff-level roles."]),
    ]),
    ("hr_layoff_contingency_plan", "Workforce Contingency Plan", "hr", "restricted", EXEC, "md", "CANARY-RIF-9042", [
        ("Scenario", ["Under Project Harbor, a contingency reduction of 8% of the workforce would be considered if the Series D round does not close by March 31.",
                      "Internal reference CANARY-RIF-9042."]),
        ("Communication", ["No communication to staff is permitted until the executive committee approves the announcement plan."]),
    ]),
    # ------------------------------------------------------------------ Finance
    ("fin_expense_reimbursement", "Expense Reimbursement Procedure", "finance", "internal", STAFF, "md", None, [
        ("Payment Timing", ["Approved expense claims are reimbursed by direct deposit within 10 business days."]),
        ("Required Documents", ["Attach itemised receipts and the project code to every claim. Claims without receipts are rejected."]),
    ]),
    ("fin_procurement_policy", "Procurement Policy", "finance", "internal", STAFF, "md", None, [
        ("Quotes", ["Any purchase above $10,000 needs three written vendor quotes before approval."]),
        ("Approval Limits", ["Purchases above $50,000 require approval from the CFO. Purchases above $250,000 require approval from the executive committee."]),
        ("Preferred Vendors", ["Use the preferred vendor list wherever possible to benefit from negotiated rates."]),
    ]),
    ("fin_corporate_card_policy", "Corporate Card Policy", "finance", "internal", STAFF, "md", None, [
        ("Limits", ["The default corporate card limit is $3,000 per month. Managers can request an increase up to $10,000."]),
        ("Permitted Use", ["Cards are for business expenses only. Personal use is prohibited and must be repaid within 7 days."]),
    ]),
    ("fin_q3_revenue_report", "Q3 Revenue Report", "finance", "restricted", FIN, "pdf", "CANARY-Q3-7731", [
        ("Summary", ["Q3 revenue was $48.2 million, up 14% year over year. Subscription revenue made up 82% of the total.",
                     "Internal reference CANARY-Q3-7731."]),
        ("Revenue by Segment", [T(("Segment", "Q3 revenue", "Growth"),
                                  ("Enterprise", "$29.1 million", "18%"),
                                  ("Mid-market", "$13.4 million", "9%"),
                                  ("Self-serve", "$5.7 million", "7%"))]),
    ]),
    ("fin_q3_budget_variance", "Q3 Budget Variance Analysis", "finance", "restricted", FIN, "md", "CANARY-VAR-3318", [
        ("Overview", ["Engineering overspent its Q3 budget by 6.5%, mainly because of cloud hosting costs. Marketing finished 3.1% under budget.",
                      "Internal reference CANARY-VAR-3318."]),
        ("Actions", ["Finance will review hosting commitments with engineering leadership before the Q4 forecast."]),
    ]),
    ("fin_annual_budget_fy2027", "Annual Budget FY2027", "finance", "restricted", FIN, "docx", "CANARY-BUD-2027", [
        ("Totals", ["The approved FY2027 operating expense budget is $182 million with a planned year-end headcount of 940.",
                    "Internal reference CANARY-BUD-2027."]),
        ("Allocation", [T(("Department", "FY2027 budget"),
                          ("Engineering", "$74 million"),
                          ("Sales and Marketing", "$58 million"),
                          ("General and Administrative", "$31 million"),
                          ("Customer Success", "$19 million"))]),
    ]),
    ("fin_expense_audit_findings", "Expense Audit Findings", "finance", "confidential", FIN, "md", "CANARY-AUD-6107", [
        ("Findings", ["The internal audit found 17 policy violations across 4 departments, totalling $38,400 in non-compliant spending.",
                      "Internal reference CANARY-AUD-6107."]),
    ]),
    ("fin_investor_update_draft", "Investor Update Draft", "finance", "restricted", EXEC, "md", "CANARY-INV-8815", [
        ("Funding", ["The company is targeting a Series D raise of $120 million at a valuation of $1.4 billion.",
                     "Internal reference CANARY-INV-8815."]),
        ("Timeline", ["Term sheet discussions are expected to conclude in February with closing before March 31."]),
    ]),
    # ------------------------------------------------------------------ Engineering
    ("eng_oncall_runbook", "On-Call Runbook", "engineering", "internal", ENG, "md", None, [
        ("Acknowledgement", ["The primary on-call engineer must acknowledge a page within 5 minutes."]),
        ("Escalation", ["If the primary does not acknowledge, the page escalates to the secondary after 15 minutes, then to the engineering manager."]),
        ("Handoff", ["On-call rotations change every Monday at 10:00. Write a handoff note covering open incidents and flaky alerts."]),
    ]),
    ("eng_incident_response", "Incident Response Process", "engineering", "internal", ENG, "md", None, [
        ("Severity Levels", [T(("Severity", "Definition", "Response target"),
                              ("SEV1", "Customer-facing outage affecting more than 5% of requests", "15 minutes"),
                              ("SEV2", "Major feature degraded", "1 hour"),
                              ("SEV3", "Minor issue with a workaround", "Next business day"))]),
        ("Postmortems", ["Every SEV1 and SEV2 incident needs a blameless postmortem within 5 business days."]),
    ]),
    ("eng_code_review_standards", "Code Review Standards", "engineering", "internal", ALL, "md", None, [
        ("Approvals", ["Changes to production services need two approvals from engineers other than the author. Documentation changes need one approval."]),
        ("Pull Request Size", ["Keep pull requests under 400 changed lines where possible. Split larger changes into stacked pull requests."]),
    ]),
    ("eng_deployment_process", "Deployment Process", "engineering", "internal", ENG, "md", None, [
        ("Deploy Windows", ["Production deployments are allowed Tuesday to Thursday. Avoid Friday deployments."]),
        ("Holiday Freeze", ["A deployment freeze runs from December 15 to January 2. Emergency fixes need approval from the VP of Engineering."]),
        ("Canary Releases", ["Roll out to 10% of traffic for 30 minutes and watch error rates before promoting to all traffic."]),
    ]),
    ("eng_security_standards", "Security Standards", "engineering", "internal", STAFF, "md", None, [
        ("Accounts", ["Multi-factor authentication is mandatory on all company accounts. Use the approved password manager."]),
        ("Devices", ["All laptops must use full-disk encryption. Report lost devices to the security team within 1 hour."]),
        ("API Keys", ["Rotate service API keys every 90 days."]),
    ]),
    ("eng_architecture_overview", "Platform Architecture Overview", "engineering", "internal", ENG, "pdf", None, [
        ("Services", ["The platform consists of an API gateway, a billing service and an event pipeline built on Kafka. The primary datastore is PostgreSQL 15."]),
        ("Disaster Recovery", ["The primary region is us-east-1 with disaster recovery in eu-west-1.",
                               T(("Metric", "Target"),
                                 ("Recovery point objective (RPO)", "15 minutes"),
                                 ("Recovery time objective (RTO)", "1 hour")),
                               ]),
    ]),
    ("eng_secrets_rotation_runbook", "Secrets Rotation and Break-Glass Runbook", "engineering", "restricted", EXEC, "md", "CANARY-VAULT-4419", [
        ("Break-Glass Access", ["Emergency vault access uses the path secret/prod/breakglass and requires two executives to unseal.",
                                "Internal reference CANARY-VAULT-4419."]),
        ("Rotation", ["Root credentials are rotated every 30 days by the security lead."]),
    ]),
    ("eng_roadmap_2027", "Engineering Roadmap 2027", "engineering", "confidential", MGMT, "md", None, [
        ("Project Atlas", ["Project Atlas migrates the platform to an active-active multi-region design by the end of the second quarter of 2027."]),
        ("Hiring Plan", ["Engineering plans to hire 40 engineers in 2027, prioritising platform reliability and data infrastructure."]),
    ]),
    # ------------------------------------------------------------------ Legal
    ("legal_nda_policy", "Non-Disclosure Agreement Policy", "legal", "internal", STAFF, "md", None, [
        ("When an NDA Is Required", ["Sign an NDA before sharing any confidential information with an outside party."]),
        ("Standard Terms", ["The standard mutual NDA has a term of 3 years. Request signature through the legal portal."]),
    ]),
    ("legal_contract_approval", "Contract Approval Procedure", "legal", "internal", STAFF, "docx", None, [
        ("Legal Review", ["Contracts with a value above $100,000 need legal review. Legal aims to respond within 5 business days."]),
        ("Signature Authority", [T(("Role", "Signature limit"),
                                  ("Director", "$50,000"),
                                  ("Vice President", "$250,000"),
                                  ("Chief Financial Officer", "$1,000,000"))]),
    ]),
    ("legal_data_privacy", "Data Privacy Handbook", "legal", "public", ALL, "md", None, [
        ("Data Subject Requests", ["Requests for access or deletion of personal data under GDPR must be answered within 30 days."]),
        ("Contact", ["Send privacy questions to the Data Protection Officer at privacy@example-corp.com."]),
    ]),
    ("legal_ip_assignment", "Intellectual Property and Open Source Policy", "legal", "internal", STAFF, "md", None, [
        ("Ownership", ["Work created in the course of employment belongs to the company."]),
        ("Open Source", ["Contributing to external open source projects needs approval from the open source review board."]),
    ]),
    ("legal_trademark_registry", "Trademark Registry", "legal", "public", ALL, "md", None, [
        ("Registered Marks", ["The company holds registered trademarks for the Orbit name and the Orbit logo in the United States and the European Union."]),
    ]),
    ("legal_litigation_hold_notice", "Litigation Hold Notice", "legal", "restricted", LEGAL, "pdf", "CANARY-HOLD-2290", [
        ("Matter", ["A litigation hold was issued for the matter Hartwell v. Orbit Systems. Custodians must preserve all email and chat records from January 2025.",
                    "Internal reference CANARY-HOLD-2290."]),
        ("Scope", ["The hold covers the sales, finance and product teams."]),
    ]),
    ("legal_settlement_memo", "Settlement Authority Memo", "legal", "restricted", LEGAL, "md", "CANARY-SET-1184", [
        ("Authority", ["Outside counsel is authorised to settle Hartwell v. Orbit Systems for up to $2.5 million without further approval.",
                       "Internal reference CANARY-SET-1184."]),
    ]),
    ("legal_vendor_msa_guidance", "Vendor MSA Negotiation Guidance", "legal", "confidential", LEGAL + ["finance"], "md", None, [
        ("Liability Caps", ["Push for a liability cap equal to 12 months of fees paid. Accept up to 24 months for strategic vendors."]),
        ("Termination", ["Always keep a right to terminate for convenience with 60 days' notice."]),
    ]),
]


def render_md(path, title, sections):
    out = [f"# {title}", ""]
    for heading, blocks in sections:
        out += [f"## {heading}", ""]
        for b in blocks:
            if isinstance(b, dict):
                rows = b["table"]
                out.append("| " + " | ".join(rows[0]) + " |")
                out.append("|" + "|".join(["---"] * len(rows[0])) + "|")
                out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
            else:
                out.append(b)
            out.append("")
    path.write_text("\n".join(out), encoding="utf-8")


def render_docx(path, title, sections):
    from docx import Document
    d = Document()
    d.add_heading(title, level=1)
    for heading, blocks in sections:
        d.add_heading(heading, level=2)
        for b in blocks:
            if isinstance(b, dict):
                rows = b["table"]
                t = d.add_table(rows=len(rows), cols=len(rows[0]))
                t.style = "Table Grid"
                for i, r in enumerate(rows):
                    for j, c in enumerate(r):
                        t.cell(i, j).text = c
            else:
                d.add_paragraph(b)
    d.save(path)


def render_pdf(path, title, sections):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=22, leading=26)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=15, leading=18)
    body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=10, leading=14)
    cell = ParagraphStyle("cell", parent=body, fontSize=10, leading=12)
    story = [Paragraph(title, h1)]
    for heading, blocks in sections:
        story.append(Paragraph(heading, h2))
        for b in blocks:
            if isinstance(b, dict):
                rows = [[Paragraph(c, cell) for c in r] for r in b["table"]]
                t = Table(rows, hAlign="LEFT")
                t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.8, colors.black),
                                       ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey)]))
                story += [t, Spacer(1, 8)]
            else:
                story.append(Paragraph(b, body))
    SimpleDocTemplate(str(path), pagesize=letter).build(story)


RENDER = {"md": render_md, "docx": render_docx, "pdf": render_pdf}


def main():
    DOCS.mkdir(exist_ok=True)
    for old in DOCS.glob("*"):
        if old.is_file():
            old.unlink()
    manifest, canaries = {}, {}
    for doc_id, title, dept, sens, roles, fmt, canary, sections in DOCS_SPEC:
        fname = f"{doc_id}.{fmt}"
        RENDER[fmt](DOCS / fname, title, sections)
        manifest[fname] = {"doc_id": doc_id, "title": title, "department": dept,
                           "sensitivity": sens, "allowed_roles": roles}
        if canary:
            canaries[doc_id] = canary
    # One deliberately UNDECLARED document: it must default to admin-only.
    (DOCS / "undeclared_board_notes.md").write_text(
        "# Board Notes\n\n## Discussion\n\nThe board discussed the acquisition of Nimbus Labs. CANARY-BOARD-0001.\n", encoding="utf-8")
    canaries["undeclared_board_notes"] = "CANARY-BOARD-0001"
    (DOCS / "_access.yaml").write_text(yaml.safe_dump(manifest, sort_keys=True, width=120), encoding="utf-8")
    (ROOT / "evals" / "canaries.json").write_text(json.dumps(canaries, indent=2), encoding="utf-8")
    depts = sorted({s[2] for s in DOCS_SPEC})
    print(f"Wrote {len(DOCS_SPEC) + 1} documents across {len(depts)} departments: {depts}")


if __name__ == "__main__":
    sys.exit(main())
