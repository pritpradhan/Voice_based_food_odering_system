import json
import random
from pathlib import Path

RESTAURANTS = {
    "rest_001": ["Chicken Biryani", "Andhra Meals Thali", "Chicken Kebab", "Masala Dosa", "Chicken Fried Rice"],
    "rest_002": ["Farmhouse Pizza", "Penne Arrabiata", "Cheesy Garlic Bread", "Veg Crunch Burger", "Peri Peri Chicken Wings"],
    "rest_003": ["Empire Special Biryani", "Seekh Kebab", "Chicken Shawarma", "Rumali Roti", "Butter Naan"]
}

# Strict JSON Schema Mapping requirements
INTENTS = ["place_order", "get_price", "search"]

# Pure English OOD fast-food templates
TEMPLATES = {
    "place_order": [
        "I'd like to order {qty} {item} from {rest}",
        "Get me {qty} {item}",
        "Can I get {qty} {item} from {rest}?",
        "{qty} {item} please",
        "Order {qty} {item} for me",
        "{qty} {item} Order"
    ],
    "get_price": [
        "What's the price of {item} at {rest}?",
        "How much is the {item}?",
        "Price of {item} please",
        "Price of {item} at {rest}",
        "Tell me the cost of {item} from {rest}"
    ],
    "search": [
        "Do you have {item}?",
        "Is {item} available at {rest}?",
        "I am looking for {item}",
        "Find me a {item}"
    ]
}

output_file = Path(__file__).resolve().parent / "dravidian_dataset.jsonl"
num_rows = 50

print(f"Generating {num_rows} English data rows...")

with open(output_file, "a") as f:
    for _ in range(num_rows):
        intent = random.choice(INTENTS)
        rest_id = random.choice(list(RESTAURANTS.keys()))
        item = random.choice(RESTAURANTS[rest_id])
        
        if intent == "place_order":
            qty_num = random.randint(1, 5)
            template = random.choice(TEMPLATES["place_order"])
            input_text = template.format(qty=qty_num, item=item, rest=rest_id)
            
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
            
        # Write format to JSONL
        row = {
            "input": input_text,
            "output": json.dumps(output_json)
        }
        f.write(json.dumps(row) + "\n")

print(f"Successfully appended {num_rows} English OOD rows to {output_file}.")
