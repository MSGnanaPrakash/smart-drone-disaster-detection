import random


def generate_random_gps():
    """Simulate GPS coordinates."""
    latitude = round(random.uniform(-90.0, 90.0), 6)
    longitude = round(random.uniform(-180.0, 180.0), 6)
    return latitude, longitude
