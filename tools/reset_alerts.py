import os, csv, glob

BASE = "data/alerts"

# reset CSV
csv_path = os.path.join(BASE, "alerts.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["ts","camera","type","track_id","frame_idx","redacted_path","evidence_path"])
print(f"✔ Reset {csv_path}")

# clear redacted & evidence
for folder in ["redacted", "evidence"]:
    path = os.path.join(BASE, folder)
    for f in glob.glob(os.path.join(path, "*")):
        os.remove(f)
    print(f"✔ Cleared {folder}/")
