import requests

def fetch_jordan_weather():
    """
    Fetches current weather for Amman, Irbid, and Ma'an.
    Returns a dictionary of results.
    """
    regions = {
        'Central (Amman)': {'lat': 31.95, 'lon': 35.91},
        'North (Irbid)': {'lat': 32.55, 'lon': 35.85},
        'South (Ma\'an)': {'lat': 30.19, 'lon': 35.73}
    }
    
    results = {}
    
    for name, coords in regions.items():
        try:
            url = f"https://api.open-meteo.com/v1/forecast?latitude={coords['lat']}&longitude={coords['lon']}&current=temperature_2m,relative_humidity_2m,wind_speed_10m&daily=precipitation_sum&timezone=auto&forecast_days=1"
            response = requests.get(url, timeout=10)
            data = response.json()
            
            results[name] = {
                'temp': data['current']['temperature_2m'],
                'humidity': data['current']['relative_humidity_2m'],
                'wind': data['current']['wind_speed_10m'],
                'rain_sum': data['daily']['precipitation_sum'][0]
            }
        except Exception as e:
            print(f"Error fetching for {name}: {e}")
            results[name] = None
            
    return results

if __name__ == "__main__":
    weather = fetch_jordan_weather()
    print(weather)
