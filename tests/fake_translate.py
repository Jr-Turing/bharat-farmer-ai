"""Stand-in for translate_queries.py (which needs GPU): fills query_native with fake native-script text."""
import pandas as pd
df = pd.read_csv("data/kcc_clean.csv").fillna("")
nat = {"hi": "फसल में कीड़े नियंत्रण कैसे करें", "mr": "पिकामध्ये किडी नियंत्रण कसे करावे", "gu": "પાકમાં જીવાત નિયંત્રણ કેવી રીતે કરવું"}
df["query_native"] = [nat[l] + " " + c.lower().replace(" ", "") + " " + str(i % 17) for i, (l, c) in enumerate(zip(df["lang"], df["crop"]))]
df.to_csv("data/kcc_translated.csv", index=False)
