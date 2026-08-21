"""
taxonomy.py
------------
Curated Sector -> Category -> Product hierarchy used to drive the
dropdown selectors in the UI. Each leaf product maps to a search
keyword string used to query the data sources.

This is intentionally a plain nested dict so it's trivial to extend —
add a sector, a category under it, or a product under that, and it
shows up in the UI automatically.
"""

TAXONOMY = {
    "Fashion & Apparel": {
        "Footwear": ["Running shoes", "Sneakers", "Formal shoes", "Sandals", "Sports shoes"],
        "Apparel": ["T-shirts", "Jeans", "Ethnic wear", "Activewear", "Winter jackets"],
        "Accessories": ["Sunglasses", "Handbags", "Wristwatches"],
    },
    "Electronics": {
        "Smartphones": ["iPhone", "Samsung Galaxy", "OnePlus", "Budget smartphones", "Foldable phones"],
        "Computing": ["Gaming laptop", "MacBook", "Chromebook", "Tablet"],
        "Wearables": ["Smartwatch", "Wireless earbuds", "Fitness band"],
        "Home Electronics": ["Smart TV", "Bluetooth speaker", "Home theatre"],
    },
    "Automotive": {
        "Two-Wheelers": ["Electric scooter", "Motorcycle", "Electric bike"],
        "Four-Wheelers": ["Electric car", "SUV", "Hatchback", "Sedan"],
        "Accessories": ["Car insurance", "Dash cam", "Car detailing"],
    },
    "Beauty & Personal Care": {
        "Skincare": ["Sunscreen", "Face serum", "Moisturizer", "Anti-aging cream"],
        "Haircare": ["Hair oil", "Shampoo", "Hair serum", "Hair straightener"],
        "Makeup": ["Lipstick", "Foundation", "Compact powder"],
    },
    "FMCG & Food": {
        "Beverages": ["Protein shake", "Energy drink", "Green tea", "Cold coffee"],
        "Snacks": ["Protein bar", "Healthy snacks", "Instant noodles"],
        "Packaged Foods": ["Organic food", "Ready-to-eat meals"],
    },
    "Home & Living": {
        "Appliances": ["Air purifier", "Air fryer", "Robot vacuum", "Water purifier"],
        "Furniture": ["Office chair", "Sofa", "Study table"],
        "Decor": ["Wall art", "Smart lighting"],
    },
    "Finance & Fintech": {
        "Investment": ["Mutual funds", "Stock trading app", "Cryptocurrency", "Gold ETF"],
        "Payments": ["UPI", "Digital wallet", "Buy now pay later"],
        "Insurance": ["Health insurance", "Term insurance"],
    },
    "Health & Wellness": {
        "Fitness": ["Gym membership", "Yoga classes", "Home workout"],
        "Supplements": ["Whey protein", "Multivitamins", "Omega 3"],
        "Mental Health": ["Meditation app", "Therapy online"],
    },
    "Travel & Hospitality": {
        "Travel Booking": ["Flight booking", "Hotel booking", "Train tickets"],
        "Experiences": ["Adventure tourism", "Staycation"],
    },
}

CUSTOM_LABEL = "Other / type your own"


def get_sectors():
    return list(TAXONOMY.keys())


def get_categories(sector: str):
    return list(TAXONOMY.get(sector, {}).keys())


def get_products(sector: str, category: str):
    products = TAXONOMY.get(sector, {}).get(category, [])
    return products + [CUSTOM_LABEL]
