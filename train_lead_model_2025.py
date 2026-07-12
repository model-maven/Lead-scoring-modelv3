"""
Train the lead scoring model on historical_leads_2025.csv (Jul 2024 - Jun 2025).
Outputs model_params.json and scored_leads_2025.csv.

Author:  Amir Emami
License: MIT
"""
import numpy as np, pandas as pd, json
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, classification_report

IP_TYPES = ["business","residential","datacenter","vpn_proxy"]
FEATURES = ["is_free_email","email_domain_match","domain_age_over_1yr","ship_bill_match",
            "phone_state_match","ip_state_match","is_business_phone",
            "ip_business","ip_residential","ip_datacenter","ip_vpn_proxy"]

raw = pd.read_csv("historical_leads_2025.csv")
print(f"Loaded {len(raw)} leads  |  {raw.created_at.min()} -> {raw.created_at.max()}\n")
for t in IP_TYPES: raw[f"ip_{t}"] = (raw["ip_type"]==t).astype(int)

X, y = raw[FEATURES], raw["qualified"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

logreg = Pipeline([("scale",StandardScaler()),("clf",LogisticRegression(max_iter=1000))])
logreg_cal = CalibratedClassifierCV(logreg, method="isotonic", cv=5).fit(X_tr, y_tr)
gbm = GradientBoostingClassifier(n_estimators=300,max_depth=3,learning_rate=0.05,random_state=42)
gbm_cal = CalibratedClassifierCV(gbm, method="isotonic", cv=5).fit(X_tr, y_tr)

print("="*60)
for n,m in [("Logistic Regression",logreg_cal),("Gradient Boosting  ",gbm_cal)]:
    print(f"{n}  ROC-AUC: {roc_auc_score(y_te, m.predict_proba(X_te)[:,1]):.3f}")
print("="*60)
print(classification_report(y_te, (gbm_cal.predict_proba(X_te)[:,1]>=0.5).astype(int),
                            target_names=["not qualified","qualified"]))

logreg.fit(X_tr, y_tr)
sc, clf = logreg.named_steps["scale"], logreg.named_steps["clf"]
print("LEARNED WEIGHTS:")
for f,v in pd.Series(clf.coef_[0], index=FEATURES).sort_values(ascending=False).items():
    print(f"  {f:22s} {v:+.3f}  {'#'*int(abs(v)*8)}")

raw["score"] = np.round(gbm_cal.predict_proba(raw[FEATURES])[:,1]*100, 1)
raw["bucket"] = pd.cut(raw["score"], [-1,39.9,69.9,100], labels=["COLD","WARM","HOT"])
s = raw.groupby("bucket",observed=True).agg(leads=("lead_id","count"), actually_qualified=("qualified","mean"))
s["actually_qualified"] = (s["actually_qualified"]*100).round(1).astype(str)+"%"
print("\nSCORE BUCKETS:"); print(s.to_string())

raw.sort_values("score",ascending=False).to_csv("scored_leads_2025.csv", index=False)
json.dump({"features":FEATURES,"mean":sc.mean_.round(6).tolist(),"scale":sc.scale_.round(6).tolist(),
           "coef":clf.coef_[0].round(6).tolist(),"intercept":round(float(clf.intercept_[0]),6),
           "training_period":"2024-07-01 to 2025-06-30","n_leads":int(len(raw))},
          open("model_params.json","w"), indent=1)
print("\nSaved: scored_leads_2025.csv, model_params.json")
print(json.dumps(json.load(open("model_params.json"))))
