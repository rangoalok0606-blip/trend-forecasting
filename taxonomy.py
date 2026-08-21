"""
taxonomy.py
------------
Curated Sector -> Category -> Product hierarchy used to drive the
dropdown selectors in the UI. Each leaf product maps to a search
keyword string used to query the data sources.

Plain nested dict by design — add a sector, a category under it, or a
product under that, and it shows up in the UI automatically.
"""

TAXONOMY = {
    "Fashion & Apparel": {
        "Footwear": ["Running shoes", "Sneakers", "Formal shoes", "Sandals", "Sports shoes", "Slippers"],
        "Apparel": ["T-shirts", "Jeans", "Ethnic wear", "Activewear", "Winter jackets", "Formal shirts", "Kurtas"],
        "Accessories": ["Sunglasses", "Handbags", "Wristwatches", "Belts", "Wallets"],
    },
    "Electronics": {
        "Smartphones": ["iPhone", "Samsung Galaxy", "OnePlus", "Budget smartphones", "Foldable phones", "Xiaomi"],
        "Computing": ["Gaming laptop", "MacBook", "Chromebook", "Tablet", "Desktop PC"],
        "Wearables": ["Smartwatch", "Wireless earbuds", "Fitness band"],
        "Home Electronics": ["Smart TV", "Bluetooth speaker", "Home theatre", "Projector"],
        "Cameras": ["DSLR camera", "Action camera", "Mirrorless camera"],
    },
    "Automotive": {
        "Two-Wheelers": ["Electric scooter", "Motorcycle", "Electric bike", "Scooty"],
        "Four-Wheelers": ["Electric car", "SUV", "Hatchback", "Sedan", "Pickup truck"],
        "Accessories": ["Car insurance", "Dash cam", "Car detailing", "Car tyres"],
    },
    "Beauty & Personal Care": {
        "Skincare": ["Sunscreen", "Face serum", "Moisturizer", "Anti-aging cream", "Face wash"],
        "Haircare": ["Hair oil", "Shampoo", "Hair serum", "Hair straightener", "Hair transplant"],
        "Makeup": ["Lipstick", "Foundation", "Compact powder", "Kajal"],
        "Fragrance": ["Perfume", "Deodorant"],
    },
    "FMCG & Food": {
        "Beverages": ["Protein shake", "Energy drink", "Green tea", "Cold coffee", "Soft drinks"],
        "Snacks": ["Protein bar", "Healthy snacks", "Instant noodles", "Chips"],
        "Packaged Foods": ["Organic food", "Ready-to-eat meals", "Breakfast cereal"],
        "Dairy": ["Plant based milk", "Greek yogurt", "Cheese"],
    },
    "Home & Living": {
        "Appliances": ["Air purifier", "Air fryer", "Robot vacuum", "Water purifier", "Washing machine"],
        "Furniture": ["Office chair", "Sofa", "Study table", "Mattress"],
        "Decor": ["Wall art", "Smart lighting", "Curtains"],
        "Kitchen": ["Mixer grinder", "Induction cooktop", "Non stick cookware"],
    },
    "Finance & Fintech": {
        "Investment": ["Mutual funds", "Stock trading app", "Cryptocurrency", "Gold ETF", "Fixed deposit"],
        "Payments": ["UPI", "Digital wallet", "Buy now pay later", "Credit card"],
        "Insurance": ["Health insurance", "Term insurance", "Car insurance"],
        "Lending": ["Personal loan", "Home loan", "Education loan"],
    },
    "Health & Wellness": {
        "Fitness": ["Gym membership", "Yoga classes", "Home workout", "Treadmill"],
        "Supplements": ["Whey protein", "Multivitamins", "Omega 3", "Creatine"],
        "Mental Health": ["Meditation app", "Therapy online"],
        "Healthcare": ["Health checkup", "Online doctor consultation", "Diabetes monitor"],
    },
    "Travel & Hospitality": {
        "Travel Booking": ["Flight booking", "Hotel booking", "Train tickets", "Bus booking"],
        "Experiences": ["Adventure tourism", "Staycation", "International tour packages"],
    },
    "B2B & SaaS": {
        "Productivity": ["Project management software", "CRM software", "Video conferencing tool"],
        "Marketing Tech": ["Email marketing tool", "SEO software", "Social media scheduler"],
        "AI Tools": ["AI chatbot", "AI writing tool", "AI image generator"],
    },
    "Sports & Outdoors": {
        "Fitness Gear": ["Yoga mat", "Dumbbells", "Resistance bands", "Cycling"],
        "Outdoor": ["Camping gear", "Hiking backpack", "Trekking shoes"],
        "Team Sports": ["Cricket bat", "Football boots", "Badminton racket"],
    },
    "Baby, Kids & Toys": {
        "Baby Care": ["Baby diapers", "Baby formula milk", "Baby stroller"],
        "Toys & Games": ["Educational toys", "Remote control car", "Building blocks"],
        "Kids Fashion": ["Kids school shoes", "Kids winter wear"],
    },
    "Pet Care": {
        "Pet Food": ["Dog food", "Cat food"],
        "Pet Accessories": ["Pet grooming", "Pet insurance"],
    },
    "Real Estate": {
        "Residential": ["Apartment for sale", "Rental homes", "Plot for sale"],
        "Commercial": ["Office space for rent", "Coworking space"],
    },
    "Education & EdTech": {
        "Online Learning": ["Online courses", "Coding bootcamp", "Language learning app"],
        "Exam Prep": ["UPSC coaching", "JEE coaching", "IELTS coaching"],
    },
    "Jewellery & Luxury": {
        "Jewellery": ["Gold jewellery", "Diamond ring", "Silver jewellery"],
        "Luxury Goods": ["Luxury watches", "Designer handbags"],
    },
    "Gaming & Entertainment": {
        "Gaming": ["Gaming console", "PC gaming", "Mobile gaming", "VR headset"],
        "Streaming": ["OTT subscription", "Music streaming"],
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
