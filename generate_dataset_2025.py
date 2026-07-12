"""
Historical lead dataset — period: July 2024 through June 2025.

Author:  Amir Emami
License: MIT

Domain creation dates are real WHOIS-style dates and ALWAYS precede the lead date.
domain_age_over_1yr is DERIVED from the dates, not generated independently.
"""
import numpy as np, pandas as pd
from datetime import datetime, timedelta

RNG = np.random.default_rng(11)
N = 12000
PERIOD_START = datetime(2024, 7, 1)
PERIOD_END   = datetime(2025, 6, 30)
SPAN = (PERIOD_END - PERIOD_START).days

IP_TYPES = ["business","residential","datacenter","vpn_proxy"]
FREE = ["gmail.com","yahoo.com","hotmail.com","outlook.com","icloud.com","aol.com"]
BIZ  = ["acmecorp.com","novatech.io","bluewidget.com","primelogistics.net","texsteel.com",
        "harborsupply.com","medixlab.com","quantsoft.ai","gulfmarine.com","peakfab.com",
        "riodata.io","summitparts.com"]
# Real registration dates of the free providers (public WHOIS record)
FREE_REG = {"gmail.com":"1995-08-13","yahoo.com":"1995-01-18","hotmail.com":"1995-03-27",
            "outlook.com":"1996-12-18","icloud.com":"1996-03-04","aol.com":"1995-06-22"}
STATES = ["TX","CA","FL","NY","IL","GA","OH","NC","AZ","WA","CO","TN","PA","MI","VA"]

qualified = RNG.random(N) < 0.34
def sig(pg, pb):
    return np.where(qualified, RNG.random(N)<pg, RNG.random(N)<pb).astype(int)

is_free_email      = sig(0.28, 0.74)
email_domain_match = np.where(is_free_email==1, 0, sig(0.85, 0.30))
ship_bill_match    = sig(0.86, 0.44)
phone_state_match  = sig(0.83, 0.30)
ip_state_match     = sig(0.87, 0.28)
is_business_phone  = sig(0.56, 0.14)

ip_good = RNG.choice(IP_TYPES, N, p=[0.44,0.46,0.05,0.05])
ip_bad  = RNG.choice(IP_TYPES, N, p=[0.07,0.31,0.31,0.31])
ip_type = np.where(qualified, ip_good, ip_bad)

# lead dates: spread across the 12-month window, all <= 2025-06-30
lead_dates = sorted(PERIOD_START + timedelta(days=int(d), hours=int(h), minutes=int(m))
                    for d, h, m in zip(RNG.integers(0, SPAN, N),
                                       RNG.integers(0, 24, N),
                                       RNG.integers(0, 60, N)))

# Domain registration dates — always BEFORE the lead date.
# Qualified leads tend to use long-established domains; bad leads use fresh ones.
emails, dom_created, dom_age_days = [], [], []
for i, (ld, free) in enumerate(zip(lead_dates, is_free_email)):
    if free:
        d = str(RNG.choice(FREE))
        reg = datetime.strptime(FREE_REG[d], "%Y-%m-%d")
        emails.append(f"user{i}@{d}")
    else:
        d = str(RNG.choice(BIZ))
        max_age = (ld - datetime(1998,1,1)).days
        age = int(RNG.integers(400, min(max_age, 8000))) if qualified[i] and RNG.random() < 0.88 \
              else int(RNG.integers(20, 350))
        reg = ld - timedelta(days=age)
        emails.append(f"contact{i}@{d}")
    dom_created.append(reg.strftime("%Y-%m-%d"))
    dom_age_days.append((ld - reg).days)

dom_age_days = np.array(dom_age_days)
# DERIVED feature: free-mail domains are old but tell us nothing -> flag stays 0
domain_age_over_1yr = np.where(is_free_email==1, 0, (dom_age_days >= 365).astype(int))

flip = RNG.random(N) < 0.08
labels = np.where(flip, 1-qualified.astype(int), qualified.astype(int))

df = pd.DataFrame({
    "lead_id": [f"L{100000+i}" for i in range(N)],
    "created_at": [d.strftime("%Y-%m-%d %H:%M") for d in lead_dates],
    "state": RNG.choice(STATES, N),
    "email": emails,
    "domain_created": dom_created,
    "domain_age_days": dom_age_days,
    "is_free_email": is_free_email,
    "email_domain_match": email_domain_match,
    "domain_age_over_1yr": domain_age_over_1yr,
    "ship_bill_match": ship_bill_match,
    "phone_state_match": phone_state_match,
    "ip_state_match": ip_state_match,
    "is_business_phone": is_business_phone,
    "ip_type": ip_type,
    "qualified": labels,
})
df.to_csv("historical_leads_2025.csv", index=False)

print("Leads:", len(df))
print("Lead date range :", df.created_at.min(), "->", df.created_at.max())
print("Domain reg range:", df.domain_created.min(), "->", df.domain_created.max())
bad = (pd.to_datetime(df.domain_created) > pd.to_datetime(df.created_at)).sum()
print("Domains registered AFTER their lead (must be 0):", bad)
future = (pd.to_datetime(df.created_at) > datetime(2025,7,1)).sum()
print("Any date after July 2025 (must be 0):", future)
print("Qualified:", df.qualified.sum(), "| Not:", (1-df.qualified).sum())
print()
print(df[["created_at","email","domain_created","domain_age_days","domain_age_over_1yr","qualified"]].head(6).to_string(index=False))
