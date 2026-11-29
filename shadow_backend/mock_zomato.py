"""
Shadow Zomato Environment - A FastMCP mock server simulating Zomato's
restaurant search, menu lookup, and order placement APIs for Bengaluru.

Used for latency benchmarking and MCP tool-call research.
"""

import time
import random
import uuid
from mcp.server.fastmcp import FastMCP

# ─── Server Initialization ───────────────────────────────────────────────────

mcp = FastMCP("Shadow Zomato Environment")

# ─── Mock Restaurant Database (Bengaluru) ────────────────────────────────────

RESTAURANTS = {
    "rest_001": {
        "name": "Meghana Foods",
        "location": "Koramangala, Bengaluru",
        "cuisine": ["Biryani", "Andhra", "South Indian"],
        "rating": 4.5,
        "menu": {
            "biryani": {"name": "Chicken Biryani", "price": 320, "available": True},
            "thali": {"name": "Andhra Meals Thali", "price": 250, "available": True},
            "kebab": {"name": "Chicken Kebab", "price": 280, "available": True},
            "dosa": {"name": "Masala Dosa", "price": 150, "available": True},
            "fried rice": {"name": "Chicken Fried Rice", "price": 260, "available": False},
        },
    },
    "rest_002": {
        "name": "La Pino'z",
        "location": "Indiranagar, Bengaluru",
        "cuisine": ["Pizza", "Italian", "Fast Food"],
        "rating": 4.2,
        "menu": {
            "pizza": {"name": "Farmhouse Pizza (Medium)", "price": 399, "available": True},
            "pasta": {"name": "Penne Arrabiata", "price": 249, "available": True},
            "garlic bread": {"name": "Cheesy Garlic Bread", "price": 149, "available": True},
            "burger": {"name": "Veg Crunch Burger", "price": 179, "available": True},
            "wings": {"name": "Peri Peri Chicken Wings", "price": 299, "available": False},
        },
    },
    "rest_003": {
        "name": "Empire",
        "location": "Brigade Road, Bengaluru",
        "cuisine": ["Biryani", "Kebab", "North Indian"],
        "rating": 4.3,
        "menu": {
            "biryani": {"name": "Empire Special Biryani", "price": 350, "available": True},
            "kebab": {"name": "Seekh Kebab", "price": 220, "available": True},
            "shawarma": {"name": "Chicken Shawarma", "price": 180, "available": True},
            "rumali roti": {"name": "Rumali Roti", "price": 60, "available": True},
            "naan": {"name": "Butter Naan", "price": 70, "available": True},
        },
    },
}

# ─── Helpers ─────────────────────────────────────────────────────────────────


def _find_menu_entry(menu: dict, food_item: str):
    """Find a menu entry by short key, exact item name, or substring match."""
    food_key = food_item.strip().lower()
    if not food_key:
        return None
    if food_key in menu:
        return menu[food_key]
    for entry in menu.values():
        if entry["name"].lower() == food_key:
            return entry
    for key, entry in menu.items():
        if food_key in entry["name"].lower() or key in food_key:
            return entry
    return None


# ─── MCP Tools ───────────────────────────────────────────────────────────────


@mcp.tool()
def search_restaurants(food_item: str, location: str) -> dict:
    """Search for restaurants in Bengaluru that serve a given food item.

    Args:
        food_item: The food item to search for (e.g. 'biryani', 'pizza').
        location: The city or area to search in (e.g. 'Bengaluru').

    Returns:
        A dict with 'results' containing matching restaurants and their details.
    """
    start = time.perf_counter()
    print(f"[ENV LOG] search_restaurants called | food_item='{food_item}', location='{location}'")

    food_key = food_item.strip().lower()
    loc_key = location.strip().lower()

    matches = []
    for rid, rest in RESTAURANTS.items():
        # Check if location matches (city-level)
        if loc_key not in rest["location"].lower():
            continue
        # Check if the food item is on the menu or matches a cuisine tag
        menu_match = _find_menu_entry(rest["menu"], food_item) is not None
        cuisine_match = any(food_key in c.lower() for c in rest["cuisine"])
        if menu_match or cuisine_match:
            matches.append(
                {
                    "restaurant_id": rid,
                    "name": rest["name"],
                    "location": rest["location"],
                    "cuisine": rest["cuisine"],
                    "rating": rest["rating"],
                }
            )

    elapsed = (time.perf_counter() - start) * 1000
    print(f"[ENV LOG] search_restaurants completed | {len(matches)} result(s) | {elapsed:.2f} ms")

    return {
        "query": {"food_item": food_item, "location": location},
        "results": matches,
        "total": len(matches),
    }


@mcp.tool()
def get_menu_and_price(restaurant_id: str, food_item: str) -> dict:
    """Look up the menu entry and price for a food item at a specific restaurant.

    Args:
        restaurant_id: The restaurant identifier (e.g. 'rest_001').
        food_item: The food item to look up (e.g. 'biryani').

    Returns:
        A dict with the item details, price, and availability, or an error message.
    """
    start = time.perf_counter()
    print(
        f"[ENV LOG] get_menu_and_price called | restaurant_id='{restaurant_id}', food_item='{food_item}'"
    )

    restaurant = RESTAURANTS.get(restaurant_id)
    if not restaurant:
        elapsed = (time.perf_counter() - start) * 1000
        print(f"[ENV LOG] get_menu_and_price completed (error) | {elapsed:.2f} ms")
        return {"error": f"Restaurant '{restaurant_id}' not found."}

    menu_entry = _find_menu_entry(restaurant["menu"], food_item)
    if not menu_entry:
        elapsed = (time.perf_counter() - start) * 1000
        print(f"[ENV LOG] get_menu_and_price completed (not found) | {elapsed:.2f} ms")
        return {
            "error": f"'{food_item}' not found on the menu at {restaurant['name']}.",
            "available_items": [entry["name"] for entry in restaurant["menu"].values()],
        }

    elapsed = (time.perf_counter() - start) * 1000
    print(f"[ENV LOG] get_menu_and_price completed | {elapsed:.2f} ms")

    return {
        "restaurant": restaurant["name"],
        "item": menu_entry["name"],
        "price_inr": menu_entry["price"],
        "available": menu_entry["available"],
    }


@mcp.tool()
def place_order(restaurant_id: str, food_item: str, quantity: int) -> dict:
    """Place a mock order for a food item at a restaurant.

    Args:
        restaurant_id: The restaurant identifier (e.g. 'rest_001').
        food_item: The food item to order (e.g. 'biryani').
        quantity: Number of units to order (must be >= 1).

    Returns:
        A dict with order confirmation details or an error message.
    """
    start = time.perf_counter()
    print(
        f"[ENV LOG] place_order called | restaurant_id='{restaurant_id}', "
        f"food_item='{food_item}', quantity={quantity}"
    )

    restaurant = RESTAURANTS.get(restaurant_id)
    if not restaurant:
        elapsed = (time.perf_counter() - start) * 1000
        print(f"[ENV LOG] place_order completed (error) | {elapsed:.2f} ms")
        return {"error": f"Restaurant '{restaurant_id}' not found."}

    menu_entry = _find_menu_entry(restaurant["menu"], food_item)
    if not menu_entry:
        elapsed = (time.perf_counter() - start) * 1000
        print(f"[ENV LOG] place_order completed (not found) | {elapsed:.2f} ms")
        return {
            "error": f"'{food_item}' not found on the menu at {restaurant['name']}.",
            "available_items": [entry["name"] for entry in restaurant["menu"].values()],
        }

    if not menu_entry["available"]:
        elapsed = (time.perf_counter() - start) * 1000
        print(f"[ENV LOG] place_order completed (unavailable) | {elapsed:.2f} ms")
        return {
            "error": f"'{menu_entry['name']}' is currently unavailable at {restaurant['name']}.",
        }

    if quantity < 1:
        elapsed = (time.perf_counter() - start) * 1000
        print(f"[ENV LOG] place_order completed (invalid qty) | {elapsed:.2f} ms")
        return {"error": "Quantity must be at least 1."}

    total_price = menu_entry["price"] * quantity
    order_id = f"ORD-{uuid.uuid4().hex[:8].upper()}"
    eta_minutes = random.randint(20, 45)

    elapsed = (time.perf_counter() - start) * 1000
    print(f"[ENV LOG] place_order completed | order_id={order_id} | {elapsed:.2f} ms")

    return {
        "order_id": order_id,
        "restaurant": restaurant["name"],
        "item": menu_entry["name"],
        "quantity": quantity,
        "unit_price_inr": menu_entry["price"],
        "total_price_inr": total_price,
        "estimated_delivery_minutes": eta_minutes,
        "status": "confirmed",
    }


# ─── Entry Point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("[ENV LOG] Starting Shadow Zomato Environment MCP server...")
    mcp.run()
