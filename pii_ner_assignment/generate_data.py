import json
import random

# --- Configuration ---
TRAIN_COUNT = 500
DEV_COUNT = 100
START_ID_TRAIN = 101  # as per your request "utt_0101"
START_ID_DEV = 1001   # arbitrary start for dev to avoid overlap

# --- Vocabulary ---
NAMES = ["Ramesh", "Suresh", "Bonnie", "John", "Alice", "Bob", "Priya", "Rahul", "Emily", "David", "Keanu", "Sarah"]
CITIES = ["Chennai", "Delhi", "Mumbai", "New York", "Brianburgh", "London", "Paris", "Bangalore", "San Francisco"]
DOMAINS = ["gmail", "yahoo", "outlook", "hotmail", "cunningham-matthews", "example"]
TLDS = ["com", "org", "net", "in", "edu"]
DIGIT_MAP = {
    '0': 'zero', '1': 'one', '2': 'two', '3': 'three', '4': 'four',
    '5': 'five', '6': 'six', '7': 'seven', '8': 'eight', '9': 'nine'
}

# --- Generators ---

def get_phone():
    # Generate 10 random digits
    digits = "".join([str(random.randint(0, 9)) for _ in range(10)])
    
    # 50% chance to be digits, 50% chance to be words
    if random.random() > 0.5:
        return digits, "PHONE"
    else:
        # Convert to words: "nine eight seven..."
        words = " ".join([DIGIT_MAP[d] for d in digits])
        return words, "PHONE"

def get_cc():
    # Format: 4242 4242 4242 4242
    parts = ["".join([str(random.randint(0, 9)) for _ in range(4)]) for _ in range(4)]
    return " ".join(parts), "CREDIT_CARD"

def get_date():
    # Format: 10 09 2021
    d = str(random.randint(1, 31)).zfill(2)
    m = str(random.randint(1, 12)).zfill(2)
    y = str(random.randint(1980, 2025))
    return f"{d} {m} {y}", "DATE"

def get_email():
    # Format: name dot surname at domain dot com
    name = random.choice(NAMES).lower()
    surname = random.choice(NAMES).lower()
    domain = random.choice(DOMAINS)
    tld = random.choice(TLDS)
    
    # Mix of simple "name at..." and "name dot surname at..."
    if random.random() > 0.5:
        email = f"{name} dot {surname} at {domain} dot {tld}"
    else:
        email = f"{name}{random.randint(1,99)} at {domain} dot {tld}"
    return email, "EMAIL"

def get_city():
    return random.choice(CITIES), "CITY"

def get_name():
    return f"{random.choice(NAMES)} {random.choice(NAMES)}", "PERSON_NAME"

# --- Template Engine ---

TEMPLATES = [
    ("This is sample {id} and the phone is {val}.", get_phone),
    ("This is sample {id} and the date is {val}.", get_date),
    ("This is sample {id} and the credit_card is {val}.", get_cc),
    ("my email is {val}", get_email),
    ("call me on {val}", get_phone),
    ("the city is {val}", get_city),
    ("I live in {val}", get_city),
    ("my name is {val}", get_name),
    ("contact {val} immediately", get_name),
    ("payment made with {val} successfully", get_cc),
    ("reminder for {val}", get_date),
    # Complex multiple entity template
    ("my name is {val1} and email is {val2}", [get_name, get_email]), 
]

def generate_entry(utt_id):
    template_data = random.choice(TEMPLATES)
    template_str = template_data[0]
    generators = template_data[1]

    # Handle single vs multiple generators
    if not isinstance(generators, list):
        generators = [generators]

    entities = []
    current_text = template_str.replace("{id}", str(utt_id))
    
    # We need to fill slots {val}, {val1}, {val2} etc.
    # Logic: Find placeholders, generate value, replace, record indices
    
    replacements = {}
    
    # 1. Generate values first
    for i, gen_func in enumerate(generators):
        val_text, label = gen_func()
        key = "{val}" if len(generators) == 1 else f"{{val{i+1}}}"
        replacements[key] = (val_text, label)

    # 2. Construct text and find indices
    # We replace one by one to track indices correctly
    final_text = current_text
    
    # We must replace placeholders with values
    for key, (val_text, label) in replacements.items():
        start_index = final_text.find(key)
        end_index = start_index + len(val_text)
        
        final_text = final_text.replace(key, val_text, 1)
        
        entities.append({
            "start": start_index,
            "end": end_index,
            "label": label
        })
        
        # Adjust subsequent entity start indices if necessary (simple approach here assumes strict left-to-right replacement or non-overlapping placeholders)
        # Re-calculating for safety in simple script:
        # Actually, simpler method: Split by placeholder, build string part by part.
    
    # --- Safer Reconstruction for Indices ---
    # Re-doing reconstruction to ensure index accuracy
    
    if len(generators) == 1:
        prefix, suffix = current_text.split("{val}")
        val_text, label = replacements["{val}"]
        final_text = f"{prefix}{val_text}{suffix}"
        entities = [{"start": len(prefix), "end": len(prefix) + len(val_text), "label": label}]
    else:
        # Hardcoded logic for the specific multi-entity template "my name is {val1} and email is {val2}"
        if "{val1}" in current_text:
            val1, label1 = replacements["{val1}"]
            val2, label2 = replacements["{val2}"]
            
            part1, remainder = current_text.split("{val1}")
            part2, part3 = remainder.split("{val2}")
            
            final_text = part1 + val1 + part2 + val2 + part3
            
            e1 = {"start": len(part1), "end": len(part1) + len(val1), "label": label1}
            e2 = {"start": len(part1) + len(val1) + len(part2), "end": len(part1) + len(val1) + len(part2) + len(val2), "label": label2}
            entities = [e1, e2]

    return json.dumps({"id": f"utt_{utt_id:04d}", "text": final_text, "entities": entities})

# --- Main Execution ---

print("Generating data...")

with open("train_generated.jsonl", "w") as f:
    for i in range(TRAIN_COUNT):
        line = generate_entry(START_ID_TRAIN + i)
        f.write(line + "\n")

with open("dev_generated.jsonl", "w") as f:
    for i in range(DEV_COUNT):
        line = generate_entry(START_ID_DEV + i)
        f.write(line + "\n")

print(f"Done! Created train_generated.jsonl ({TRAIN_COUNT} lines) and dev_generated.jsonl ({DEV_COUNT} lines).")