import json
import random
from pathlib import Path

# Mapping of restaurants and their menu items (matching mock_zomato.py)
RESTAURANTS = {
    "rest_001": ["Chicken Biryani", "Andhra Meals Thali", "Chicken Kebab", "Masala Dosa", "Chicken Fried Rice"],
    "rest_002": ["Farmhouse Pizza", "Penne Arrabiata", "Cheesy Garlic Bread", "Veg Crunch Burger", "Peri Peri Chicken Wings"],
    "rest_003": ["Empire Special Biryani", "Seekh Kebab", "Chicken Shawarma", "Rumali Roti", "Butter Naan"]
}

# Slang and phrases for code-mixed generation
INTENTS = ["place_order", "get_price", "search"]

# Templates based on intent
# Format: "{quantity_word} {item} {phrase}" or "{item} {phrase}"
TEMPLATES = {
    "place_order": [
        # Kannada
        "{qty_kannada} {item} order maadi from {rest}",
        "Ondu {item} kodi {rest} inda",
        "{rest} nalli {qty_kannada} {item} order madi",
        "{qty_kannada} {item} beku from {rest}",
        
        # Tamil
        "{qty_tamil} {item} venum {rest} la",
        "Oru {item} add pannunga from {rest}",
        "{rest} le irundhu {qty_tamil} {item} order pannu",
        "{qty_tamil} {item} parcel podunga {rest} la",
        
        # Malayalam
        "{qty_malayalam} {item} venam {rest} ninnu",
        "Oru {item} parcel tharu {rest} il",
        "{rest} il ninnu {qty_malayalam} {item} order chey",
        "{qty_malayalam} {item} edukkamo {rest} ninnu"
    ],
    "get_price": [
        # Kannada
        "{rest} nalli {item} price eshtu?",
        "{item} bele enu {rest} alli?",
        "{rest} alli {item} rate eshtu?",
        # Tamil
        "{rest} la {item} price evvalo?",
        "{item} evalavu {rest} le?",
        "{rest} le {item} rate enna?",
        # Malayalam
        "{rest} il {item} price entha?",
        "{item} vila entha {rest} il?",
        "{rest} ninnu {item} rate ethraya?"
    ],
    "search": [
        # Kannada
        "{rest} alli {item} idya?",
        "{item} sigutta {rest} nalli?",
        # Tamil
        "{rest} la {item} irukka?",
        "{item} kedaikuma {rest} le?",
        # Malayalam
        "{rest} il {item} undo?",
        "{item} kittumo {rest} il?"
    ]
}

QUANTITIES = {
    1: {"kannada": "Ondu", "tamil": "Oru", "malayalam": "Oru"},
    2: {"kannada": "Eradu", "tamil": "Rendu", "malayalam": "Randu"},
    3: {"kannada": "Mooru", "tamil": "Moonu", "malayalam": "Moonnu"},
    4: {"kannada": "Nalakku", "tamil": "Naalu", "malayalam": "Naalu"},
    5: {"kannada": "Aidu", "tamil": "Anju", "malayalam": "Anju"}
}

output_file = Path(__file__).resolve().parent / "dravidian_dataset.jsonl"
num_rows = 400

print(f"Generating {num_rows} synthetic data rows...")

with open(output_file, "a") as f:
    for _ in range(num_rows):
        intent = random.choice(INTENTS)
        rest_id = random.choice(list(RESTAURANTS.keys()))
        item = random.choice(RESTAURANTS[rest_id])
        
        if intent == "place_order":
            qty_num = random.randint(1, 5)
            qty_words = QUANTITIES[qty_num]
            template = random.choice(TEMPLATES["place_order"])
            
            # If the template forces 1 (like "Ondu", "Oru"), set qty to 1
            if template.startswith("Ondu") or template.startswith("Oru"):
                qty_num = 1
                
            input_text = template.format(
                qty_kannada=qty_words["kannada"],
                qty_tamil=qty_words["tamil"],
                qty_malayalam=qty_words["malayalam"],
                item=item,
                rest=rest_id
            )
            
            output_json = {
                "intent": intent,
                "restaurant_id": rest_id,
                "item": item,
                "quantity": qty_num
            }
            
        elif intent == "get_price":
            template = random.choice(TEMPLATES["get_price"])
            input_text = template.format(item=item, rest=rest_id)
            output_json = {
                "intent": intent,
                "restaurant_id": rest_id,
                "item": item
            }
            
        else: # search
            template = random.choice(TEMPLATES["search"])
            input_text = template.format(item=item, rest=rest_id)
            output_json = {
                "intent": intent,
                "restaurant_id": rest_id,
                "item": item
            }
            
        # Write to JSONL
        row = {
            "input": input_text,
            "output": json.dumps(output_json)
        }
        f.write(json.dumps(row) + "\n")

print(f"Successfully appended {num_rows} rows to {output_file}.")
