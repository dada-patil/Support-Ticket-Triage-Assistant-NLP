"""
Generates a synthetic customer-support ticket dataset (tickets.csv).
Columns: message, category, priority

NOTE: This is template-based demo data. For a stronger project, replace
tickets.csv with a real dataset (same 3 columns) e.g. from Kaggle
("Customer Support Ticket Dataset") and re-run train_model.py.
"""
import random
import pandas as pd

random.seed(42)

CATEGORIES = {
    "Billing": {
        "core": [
            "I was charged twice for my {item} this month",
            "my invoice shows the wrong amount for {item}",
            "I need a refund for my {item} payment",
            "the discount code did not apply to my {item} order",
            "why was my card billed after I cancelled {item}",
            "please send me the receipt for my {item} purchase",
            "my subscription renewed without any notice",
            "there is an unknown transaction on my statement for {item}",
        ],
    },
    "Technical": {
        "core": [
            "the app crashes every time I open {item}",
            "I get an error message when I try to use {item}",
            "{item} is not loading and the screen stays blank",
            "the website is very slow and keeps freezing on {item}",
            "my {item} stopped syncing after the latest update",
            "I cannot connect to the server from {item}",
            "the upload fails with a timeout error on {item}",
            "{item} keeps showing a bug after installation",
        ],
    },
    "Account": {
        "core": [
            "I forgot my password and cannot log in to {item}",
            "please change the email address on my {item} account",
            "my account has been locked after several login attempts",
            "I want to delete my {item} account permanently",
            "I did not receive the verification code for {item}",
            "someone logged in to my {item} account without permission",
            "how do I enable two factor authentication on {item}",
            "I cannot update my profile details on {item}",
        ],
    },
    "Delivery": {
        "core": [
            "my order of {item} has not arrived yet",
            "the tracking page for my {item} has not updated in days",
            "I received the wrong {item} in my package",
            "my {item} arrived damaged and broken",
            "the courier marked my {item} as delivered but I never got it",
            "can you change the delivery address for my {item}",
            "my {item} shipment is delayed for over a week",
            "part of my order is missing, the {item} was not in the box",
        ],
    },
    "General": {
        "core": [
            "do you have a store near the city centre for {item}",
            "what are your working hours for {item} support",
            "can you tell me more about the features of {item}",
            "I would like to give feedback about {item}",
            "is there a student discount available for {item}",
            "how can I contact a manager about {item}",
            "do you plan to launch a new version of {item}",
            "thank you for the great help with {item}",
        ],
    },
}

ITEMS = ["laptop", "phone", "premium plan", "mobile app", "headphones", "tablet",
         "dashboard", "smart watch", "camera", "monthly plan", "wifi router", "software license"]

HIGH = ["URGENT", "this is critical", "I need this fixed immediately", "this is an emergency",
        "my business is stopped because of this", "ASAP please"]
MED = ["please look into this soon", "I would appreciate a quick reply",
       "this has been bothering me for a while", "kindly help me with this"]
LOW = ["no rush", "whenever you get time", "just curious", "not urgent at all",
       "when convenient"]

def build(category, tpl):
    p = random.choices(["High", "Medium", "Low"], weights=[0.3, 0.4, 0.3])[0]
    if category == "General":
        p = random.choices(["High", "Medium", "Low"], weights=[0.05, 0.25, 0.7])[0]
    if category in ("Account", "Technical") and random.random() < 0.15:
        p = "High"
    msg = tpl.format(item=random.choice(ITEMS))
    cue = {"High": HIGH, "Medium": MED, "Low": LOW}[p]
    if random.random() < 0.85:
        phrase = random.choice(cue)
        msg = f"{phrase}, {msg}" if random.random() < 0.5 else f"{msg}, {phrase}"
    if random.random() < 0.3:
        msg += random.choice([" thanks", " regards", " please help", ""])
    if p == "High" and random.random() < 0.4:
        msg += "!!!"
    if random.random() < 0.1:
        msg = msg.lower()
    return msg, p

rows = []
for cat, d in CATEGORIES.items():
    for _ in range(500):
        msg, p = build(cat, random.choice(d["core"]))
        rows.append((msg, cat, p))

df = pd.DataFrame(rows, columns=["message", "category", "priority"])
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("tickets.csv", index=False)
print("Saved tickets.csv", df.shape)
print(df.head(8).to_string())
