"""Synthetic KCC-LIKE data, ONLY to smoke-test the pipeline (English queries, regional-script answers). Never use for results.
usage: python tests/make_fake_kcc.py /tmp/fake_kcc.csv  then  python tests/fake_translate.py"""
import csv, random, sys
rng = random.Random(0)
out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/fake_kcc.csv"
crops = ["Wheat", "Cotton", "Paddy", "Groundnut", "Tomato"]
qtypes = {"Plant Protection": "control of pest attack in {c}", "Fertilizer Use and Availability": "which fertilizer dose for {c}",
          "Weed Management": "how to control weeds in {c}", "Government Schemes": "information about PM Kisan scheme for {c} farmers"}
ans_gu = "પાકમાં નીમ તેલનો છંટકાવ કરો અને નજીકના કૃષિ વિજ્ઞાન કેન્દ્રની સલાહ લો"
ans_hi = "फसल पर नीम तेल का छिड़काव करें और नज़दीकी कृषि विज्ञान केंद्र से सलाह लें"
ans_mr = "पिकावर नीम तेलाची फवारणी करा आणि जवळच्या कृषी विज्ञान केंद्राचा सल्ला घ्या"
rows = []
for i in range(3000):
    c = rng.choice(crops); qt = rng.choice(list(qtypes)); st = rng.choice(["GUJARAT", "MAHARASHTRA", "UTTAR PRADESH", "TAMILNADU"])
    q = qtypes[qt].format(c=c.lower()) + rng.choice(["", " ", " sir", " urgently", " in my field"])
    if rng.random() < .3: q += " " + str(rng.randint(1, 99))
    a = {"GUJARAT": ans_gu, "MAHARASHTRA": ans_mr, "UTTAR PRADESH": ans_hi, "TAMILNADU": "கேள்வி : வானிலை அறிக்கை நல்ல மழை"}[st]
    if rng.random() < .5: a += " " + str(rng.randint(1, 500)) + " दिन बाद" if st != "GUJARAT" else " " + str(rng.randint(1, 500)) + " દિવસ પછી"
    rows.append([st, "D", "B", "AGRICULTURE", c, qt, qt, q, a])
rows.append(["GUJARAT", "D", "B", "ANIMAL HUSBANDRY", "Cow", "Disease", "Disease", "my cow has fever what medicine", ans_gu + " dose"])
rows.append(["GUJARAT", "D", "B", "AGRICULTURE", "Cotton", "Plant Protection", "Plant Protection", "how much endosulfan for cotton pest", ans_gu])
rows.append(["GUJARAT", "D", "B", "AGRICULTURE", "Cotton", "Plant Protection", "Plant Protection", "farmer asked query on weather", ans_gu])
rows.append(["GUJARAT", "D", "B", "AGRICULTURE", "Cotton", "Plant Protection", "Plant Protection", "cotton pest control information", " ".join(str(2700 + k) for k in range(20))])
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["StateName", "DistrictName", "BlockName", "Sector", "Crop", "QueryType", "Category", "QueryText", "KccAns"]); w.writerows(rows)
