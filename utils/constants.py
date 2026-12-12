CATEGORIES = [
    "Bags",
    "Mobile Phones",
    "Wallets",
    "Umbrellas",
    "Laptops",
    "Water Bottles",
    "Earphones",
    "Other Personal Belongings",
]

METRO_LINES = [
    "Purple Line",
    "Green Line",
    "Yellow Line",
    "Pink Line",
    "Blue Line",
]

STATIONS_BY_LINE = {
    "Purple Line": [
        "Whitefield",
        "Krishnarajapura",
        "Indiranagar",
        "MG Road",
        "Majestic Interchange",
        "Vijayanagar",
        "Kengeri",
    ],
    "Green Line": [
        "Nagasandra",
        "Yeshwanthpur",
        "Mantri Square",
        "Majestic Interchange",
        "Lalbagh",
        "Jayanagar",
        "Silk Institute",
    ],
    "Yellow Line": [
        "RV Road",
        "BTM Layout",
        "Silk Board",
        "Electronic City",
        "Bommasandra",
    ],
    "Pink Line": [
        "Kalena Agrahara",
        "Dairy Circle",
        "MG Road",
        "Cantonment",
        "Nagawara",
    ],
    "Blue Line": [
        "Silk Board",
        "Marathahalli",
        "KR Puram",
        "Hebbal",
        "Airport Terminal",
    ],
}

ALL_STATIONS = sorted({station for stations in STATIONS_BY_LINE.values() for station in stations})

ITEM_STATUSES = ["waiting", "claimed"]
CLAIM_STATUSES = ["pending", "approved", "rejected"]
