# -*- coding: utf-8 -*-
"""
generate_tickets.py  --  Generates synthetic support ticket dataset (3,000 rows).
Run:  python generate_tickets.py
"""

import random
import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

TEMPLATES = {
    "Billing": [
        "I was charged twice for my subscription this month.",
        "My invoice shows an incorrect amount. Please fix this immediately.",
        "I cancelled my plan but was still billed. I need a refund.",
        "The payment failed but money was deducted from my account.",
        "I upgraded my plan and the new charge does not match the quoted price.",
        "Please send me a detailed invoice for the last 3 months.",
        "I cannot find my payment history in the billing section.",
        "My discount code was not applied to the invoice.",
        "Why was my card declined even though it has sufficient funds?",
        "I need to update my billing address and payment method.",
        "I am being charged for a feature I did not sign up for.",
        "The refund promised 10 days ago has not arrived yet.",
    ],
    "Technical Issue": [
        "The application crashes every time I try to upload a file.",
        "Login page is completely broken. I cannot access my account.",
        "The dashboard is loading blank -- nothing shows up.",
        "I am getting a 500 internal server error on all API calls.",
        "My data export keeps timing out regardless of the file size.",
        "Two-factor authentication is not sending the OTP to my phone.",
        "The mobile app freezes after the latest update.",
        "Integration with Slack stopped working after your recent deploy.",
        "I keep getting SSL certificate errors when connecting to your API.",
        "The search feature is returning incorrect and outdated results.",
        "Webhook events are not being fired to our endpoint.",
        "The bulk delete operation hangs and never completes.",
    ],
    "Account": [
        "I forgot my password and the reset email is not arriving.",
        "Please help me delete my account and all associated data.",
        "I cannot change my email address -- the form gives an error.",
        "My account was suspended without any explanation or warning.",
        "I need to transfer ownership of my workspace to a colleague.",
        "I was locked out after too many failed login attempts.",
        "How do I enable SSO login for my organization?",
        "I need to add sub-accounts for my team members.",
        "Please restore my account -- I accidentally deleted it.",
        "I cannot verify my email address. The link keeps expiring.",
        "My team member cannot accept the invitation I sent.",
        "How do I set up two-factor authentication on my account?",
    ],
    "General Query": [
        "What are your business hours and support availability?",
        "Do you offer a free trial for the enterprise plan?",
        "Can I use your service if I am based outside the United States?",
        "What is the difference between the Pro and Business plans?",
        "How many users can I add under the Team plan?",
        "Does your platform support GDPR compliance?",
        "Is there an affiliate or referral program I can join?",
        "Do you provide dedicated account managers for large teams?",
        "Can I get a demo before committing to an annual plan?",
        "What file formats are supported for data import?",
        "Is your service available as a mobile app on iOS and Android?",
        "How do I contact your sales team for a custom quote?",
    ],
    "Feature Request": [
        "It would be great if you could add dark mode to the dashboard.",
        "Please add support for bulk exporting reports as PDF.",
        "Can you integrate with QuickBooks for automatic accounting sync?",
        "I would love a Kanban board view in addition to the list view.",
        "Please add keyboard shortcuts for common actions.",
        "It would be very helpful to have scheduled email reports.",
        "Can you add a way to archive old projects instead of deleting them?",
        "Please add a native time-zone selector for international teams.",
        "I would like to see a public API for reading my usage data.",
        "Can you add support for multi-language UI?",
        "Please allow custom branding and white-labeling for agencies.",
        "I need a recurring task feature with custom intervals.",
    ],
}

PRIORITY_WEIGHTS = {
    "Billing":         {"High": 0.50, "Medium": 0.35, "Low": 0.15},
    "Technical Issue": {"High": 0.55, "Medium": 0.30, "Low": 0.15},
    "Account":         {"High": 0.25, "Medium": 0.50, "Low": 0.25},
    "General Query":   {"High": 0.10, "Medium": 0.30, "Low": 0.60},
    "Feature Request": {"High": 0.05, "Medium": 0.25, "Low": 0.70},
}

PREFIXES = ["Hi team, ", "Hello, ", "Good morning, ", "Urgent: ", "Please assist: ", "", "", ""]
SUFFIXES = [" Please resolve ASAP.", " Thank you.", " This is very frustrating.", "", ""]
CHANNELS = ["email", "web_form", "chat", "phone_callback", "api"]
AGENTS   = [f"Agent_{n}" for n in ["Alice","Bob","Carlos","Diana","Evan","Fatima","Grace","Hassan"]]

categories   = list(TEMPLATES.keys())
cat_weights  = [0.25, 0.30, 0.18, 0.15, 0.12]
start_date   = pd.Timestamp("2023-01-01")
date_range   = (pd.Timestamp("2024-12-31") - start_date).days

records = []
for i in range(1, 3001):
    cat      = random.choices(categories, weights=cat_weights)[0]
    text     = random.choice(PREFIXES) + random.choice(TEMPLATES[cat]) + random.choice(SUFFIXES)
    pw       = PRIORITY_WEIGHTS[cat]
    priority = random.choices(list(pw.keys()), weights=list(pw.values()))[0]
    created  = start_date + pd.Timedelta(days=random.randint(0, date_range))
    res_hrs  = {"High": random.randint(1,8), "Medium": random.randint(4,48), "Low": random.randint(12,120)}[priority]
    records.append({
        "ticket_id": f"TKT-{i:05d}", "created_at": created.strftime("%Y-%m-%d"),
        "channel": random.choice(CHANNELS), "assigned_agent": random.choice(AGENTS),
        "category": cat, "priority": priority,
        "resolution_hours": res_hrs, "ticket_text": text,
    })

df = pd.DataFrame(records)
df.to_csv("d:/summer/internships/FutureInterns/task-2/support_tickets.csv", index=False)
print(f"[OK] Dataset saved -- {len(df):,} tickets")
print("\nCategory distribution:\n", df["category"].value_counts().to_string())
print("\nPriority distribution:\n", df["priority"].value_counts().to_string())
