import json
import random

# --- Configuration ---
DEV_COUNT = 100
START_ID = 2000  # distinct ID range

# --- Vocabulary (Same entities, different contexts) ---
NAMES = ["Ramesh", "Suresh", "Bonnie", "John", "Alice", "Bob", "Priya", "Rahul", "Emily", "David", "Keanu", "Sarah", "Michael", "Linda"]
CITIES = ["Chennai", "Delhi", "Mumbai", "New York", "Brianburgh", "London", "Paris", "Bangalore", "San Francisco", "Tokyo", "Berlin"]
DOMAINS = ["gmail", "yahoo", "outlook", "hotmail", "company", "gov"]
TLDS = ["com", "org", "net", "in", "edu"]
DIGIT_MAP = {
    '0': 'zero', '1': 'one', '2': 'two', '3': 'three', '4': 'four',
    '5': 'five', '6': 'six', '7': 'seven', '8': 'eight', '9': 'nine'
}

# --- Entity Generators (Same formats, as the Model needs to learn these formats) ---

def get_phone():
    digits = "".join([str(random.randint(0, 9)) for _ in range(10)])
    if random.random() > 0.5:
        return digits, "PHONE"
    else:
        words = " ".join([DIGIT_MAP[d] for d in digits])
        return words, "PHONE"

def get_cc():
    parts = ["".join([str(random.randint(0, 9)) for _ in range(4)]) for _ in range(4)]
    return " ".join(parts), "CREDIT_CARD"

def get_date():
    d = str(random.randint(1, 31)).zfill(2)
    m = str(random.randint(1, 12)).zfill(2)
    y = str(random.randint(1990, 2030))
    return f"{d} {m} {y}", "DATE"

def get_email():
    name = random.choice(NAMES).lower()
    surname = random.choice(NAMES).lower()
    domain = random.choice(DOMAINS)
    tld = random.choice(TLDS)
    # The crucial "dot/at" format
    return f"{name} dot {surname} at {domain} dot {tld}", "EMAIL"

def get_city():
    return random.choice(CITIES), "CITY"

def get_name():
    return f"{random.choice(NAMES)} {random.choice(NAMES)}", "PERSON_NAME"

# --- NEW PATTERNS (Completely different from Train) ---
# Previous train data used "This is sample X...", "My name is..."
# These use questions, business logic, complaints, and casual chat.

DEV_TEMPLATES = [
    # Business / Formal contexts
    ("Please forward the report to {val} by EOD.", get_email),
    ("The transaction on card {val} was declined.", get_cc),
    ("Our records show the meeting is on {val} this year.", get_date),
    ("You can reach the helpdesk at {val} for support.", get_phone),
    ("Is {val} currently in the office?", get_name),
    
    # Casual / Chat contexts
    ("Heading to {val} for the holidays!", get_city),
    ("Hey, did you get a text from {val}?", get_phone),
    ("I think {val} is the wrong email address.", get_email),
    ("Don't forget the party on {val} guys.", get_date),
    ("We need to ask {val} about the keys.", get_name),
    
    # Inquiry / Action contexts
    ("Refund the amount to {val} immediately.", get_cc),
    ("Does the bus go to {val}?", get_city),
    ("Why is {val} contacting me?", get_email),
    ("Dial {val} if it is an emergency.", get_phone),
    ("Booking confirmed for {val} thanks.", get_name),
]

def generate_entry(utt_id):
    template_data = random.choice(DEV_TEMPLATES)
    template_str = template_data[0]
    generator = template_data[1]

    # Generate the entity
    val_text, label = generator()
    
    # Replace placeholder
    # We split to ensure perfect index calculation
    parts = template_str.split("{val}")
    prefix = parts[0]
    suffix = parts[1]
    
    final_text = f"{prefix}{val_text}{suffix}"
    
    entities = [{
        "start": len(prefix),
        "end": len(prefix) + len(val_text),
        "label": label
    }]

    return json.dumps({"id": f"utt_{utt_id}", "text": final_text, "entities": entities})

# --- Main Execution ---

print("Generating UNSEEN Dev data...")

with open("dev_unseen.jsonl", "w") as f:
    for i in range(DEV_COUNT):
        line = generate_entry(START_ID + i)
        f.write(line + "\n")

print(f"Done! Created dev_unseen.jsonl ({DEV_COUNT} lines).")