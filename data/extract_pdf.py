import pdfplumber
import pandas as pd
import re

PDF_PATH = "data/Forecasting Case- Study.xlsx - Sheet1.pdf"
OUT_PATH = "data/sales_data.csv"

print("[INFO] Extracting text from PDF (231 pages)...")

all_text = []
with pdfplumber.open(PDF_PATH) as pdf:
    total = len(pdf.pages)
    for i, page in enumerate(pdf.pages):
        text = page.extract_text()
        if text:
            all_text.append(text)
        if (i + 1) % 20 == 0:
            print(f"[INFO] Processed {i+1}/{total} pages...")

full_text = "\n".join(all_text)

# Fix: insert space where state name runs directly into date digit
# e.g. "Massachusetts1/12/2019" → "Massachusetts 1/12/2019"
full_text = re.sub(r'([A-Za-z])(\d{1,2}/\d{1,2}/\d{4})', r'\1 \2', full_text)

rows = []

for line in full_text.split("\n"):
    line = line.strip()

    # Skip empty lines and header
    if not line or line.lower().startswith("state"):
        continue

    # Match: Alabama 1/12/2019 ( 109,574,036) Beverages
    #        ^STATE^  ^DATE^    ^^^^^TOTAL^^^^ ^CATEGORY^
    m = re.match(
        r"^([A-Za-z][A-Za-z ]+?)"           # State (non-greedy)
        r"\s+(\d{1,2}/\d{1,2}/\d{4})"       # Date
        r"\s+\(\s*([\d,]+)\s*\)"             # ( total )
        r"\s+([A-Za-z][A-Za-z ]*)$",         # Category
        line
    )

    if m:
        state, date, total, category = m.groups()
        rows.append({
            "state":    state.strip(),
            "date":     date.strip(),
            "total":    int(total.replace(",", "")),
            "category": category.strip()
        })
    else:
        # Try without parentheses (fallback)
        m2 = re.match(
            r"^([A-Za-z][A-Za-z ]+?)"
            r"\s+(\d{1,2}/\d{1,2}/\d{4})"
            r"\s+([\d,]+)"
            r"\s+([A-Za-z][A-Za-z ]*)$",
            line
        )
        if m2:
            state, date, total, category = m2.groups()
            rows.append({
                "state":    state.strip(),
                "date":     date.strip(),
                "total":    int(total.replace(",", "")),
                "category": category.strip()
            })

print(f"\n[INFO] Total rows parsed: {len(rows)}")

if len(rows) == 0:
    print("[DEBUG] First 5 lines repr:")
    lines = [l.strip() for l in full_text.split("\n") if l.strip()]
    for l in lines[1:6]:
        print(repr(l))
else:
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df["total"] = pd.to_numeric(df["total"], errors="coerce")
    df = df[df["state"].str.lower() != "state"].reset_index(drop=True)

    # Fix truncated state names from PDF rendering
    state_fixes = {
        "New Hampshir":  "New Hampshire",
        "New Hampshi":   "New Hampshire",
        "North Carolin": "North Carolina",
        "South Carolin": "South Carolina",
        "West Virgini":  "West Virginia",
        "Pennsylvani":   "Pennsylvania",
        "Rhode Islan":   "Rhode Island",
        "South Dakot":   "South Dakota",
        "North Dakot":   "North Dakota",
    }
    df["state"] = df["state"].replace(state_fixes)

    print(f"[INFO] Shape        : {df.shape}")
    print(f"[INFO] Date range   : {df['date'].min()} → {df['date'].max()}")
    print(f"[INFO] States ({df['state'].nunique()}) : {sorted(df['state'].unique())}")
    print(f"[INFO] Null totals  : {df['total'].isna().sum()}")
    print(f"\n[SAMPLE]\n{df.head(10).to_string()}")

    df.to_csv(OUT_PATH, index=False)
    print(f"\n[SUCCESS] Saved → {OUT_PATH}")