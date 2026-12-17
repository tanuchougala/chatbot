"""
AgriSathi web and weather retrieval.

Tavily is used only for agricultural information, advisories, schemes and news.
Open-Meteo is used for current conditions and forecast data.
No API key is required for Open-Meteo's public forecast/geocoding endpoints.
"""

import json
import os
import re
from pathlib import Path
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

from dotenv import load_dotenv
from tavily import TavilyClient

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

TRUSTED_DOMAINS = [
    "icar.gov.in",
    "icar.org.in",
    "imd.gov.in",
    "agmarknet.gov.in",
    "enam.gov.in",
    "agriwelfare.gov.in",
    "agricoop.nic.in",
    "pmkisan.gov.in",
    "krishijagran.com",
]

WEATHER_TERMS = (
    "weather forecast", "current weather", "weather today", "weather tomorrow",
    "forecast for", "temperature in", "temperature at", "rainfall forecast",
    "rain forecast", "will it rain", "chance of rain", "humidity in",
    "wind speed in", "weather this week", "forecast today", "forecast tomorrow"
)

def is_weather_query(query: str) -> bool:
    text = str(query or "").lower()
    return any(term in text for term in WEATHER_TERMS)

def extract_weather_location(query: str) -> str:
    """Extract a place after 'in', 'for' or 'at'; return empty if ambiguous."""
    text = str(query or "").strip()
    patterns = [
        r"\b(?:in|for|at|near)\s+([A-Za-z][A-Za-z .'-]{1,60}?)(?:[?!.;,]|$)",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            place = matches[-1].strip(" .,'\"")
            place = re.sub(
                r"\b(today|tomorrow|this week|next week|currently|right now)\b.*$",
                "", place, flags=re.IGNORECASE
            ).strip(" .,'\"")
            if place:
                return place
    return ""

def _http_json(url: str) -> dict:
    request = Request(
        url,
        headers={"User-Agent": "AgriSathi/1.0 (weather forecast client)"}
    )
    with urlopen(request, timeout=15) as response:
        if response.status != 200:
            raise RuntimeError(f"Weather service returned HTTP {response.status}")
        return json.loads(response.read().decode("utf-8"))

def get_weather_forecast(location: str, forecast_days: int = 3) -> str:
    """
    Resolve a place with Open-Meteo geocoding, then fetch current and daily forecast.
    Returns a dated, timezone-aware plain-text summary or raises a clear exception.
    """
    location = str(location or "").strip()
    if not location:
        raise ValueError("A city, district or village is required.")

    geo_url = "https://geocoding-api.open-meteo.com/v1/search?" + urlencode({
        "name": location,
        "count": 5,
        "language": "en",
        "format": "json",
    })
    geo = _http_json(geo_url)
    places = geo.get("results") or []
    if not places:
        raise LookupError(f"Could not find a location matching '{location}'.")

    # Prefer an exact/closest name match; otherwise use the top geocoding result.
    place = next(
        (p for p in places if p.get("name", "").casefold() == location.casefold()),
        places[0]
    )
    latitude = place["latitude"]
    longitude = place["longitude"]
    place_name = place.get("name", location)
    admin = place.get("admin1", "")
    country = place.get("country", "")
    timezone = place.get("timezone", "auto")

    forecast_url = "https://api.open-meteo.com/v1/forecast?" + urlencode({
        "latitude": latitude,
        "longitude": longitude,
        "current": (
            "temperature_2m,relative_humidity_2m,apparent_temperature,"
            "is_day,precipitation,rain,showers,snowfall,weather_code,"
            "wind_speed_10m,wind_direction_10m"
        ),
        "daily": (
            "weather_code,temperature_2m_max,temperature_2m_min,"
            "precipitation_probability_max,precipitation_sum,"
            "wind_speed_10m_max"
        ),
        "forecast_days": max(1, min(int(forecast_days), 7)),
        "timezone": timezone,
    })
    data = _http_json(forecast_url)

    current = data.get("current") or {}
    daily = data.get("daily") or {}
    lines = [
        f"Location: {place_name}, {admin}, {country}".strip(", "),
        f"Timezone: {data.get('timezone', timezone)}",
        f"Forecast generated from Open-Meteo. Current observation time: {current.get('time', 'not supplied')}.",
    ]

    if current:
        lines.append(
            "Current conditions: "
            f"temperature {current.get('temperature_2m', 'not supplied')} °C; "
            f"feels-like {current.get('apparent_temperature', 'not supplied')} °C; "
            f"relative humidity {current.get('relative_humidity_2m', 'not supplied')}%; "
            f"precipitation {current.get('precipitation', 'not supplied')} mm; "
            f"rain {current.get('rain', 'not supplied')} mm; "
            f"wind {current.get('wind_speed_10m', 'not supplied')} km/h; "
            f"weather code {current.get('weather_code', 'not supplied')}."
        )

    dates = daily.get("time") or []
    for i, date in enumerate(dates):
        def value(key):
            values = daily.get(key) or []
            return values[i] if i < len(values) else "not supplied"
        lines.append(
            f"Daily forecast for {date}: "
            f"minimum {value('temperature_2m_min')} °C; "
            f"maximum {value('temperature_2m_max')} °C; "
            f"maximum precipitation probability {value('precipitation_probability_max')}%; "
            f"precipitation total {value('precipitation_sum')} mm; "
            f"maximum wind {value('wind_speed_10m_max')} km/h; "
            f"weather code {value('weather_code')}."
        )

    lines.append(
        "Important: use the exact forecast dates above. Do not describe a past date "
        "as an upcoming forecast. Weather can change; this is model forecast data, "
        "not an official severe-weather warning."
    )
    return "\n".join(lines)

def is_trusted_source(url: str) -> bool:
    try:
        hostname = urlparse(url).hostname
        if not hostname:
            return False
        hostname = hostname.lower()
        return any(
            hostname == domain or hostname.endswith("." + domain)
            for domain in TRUSTED_DOMAINS
        )
    except Exception:
        return False

def search_agriculture_web(query: str, max_results: int = 5) -> list:
    """Search trusted agricultural sources with Tavily; not for weather forecasts."""
    if not query or not query.strip():
        return []
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        print("[AgriSathi] TAVILY_API_KEY not found in .env")
        return []

    results_list = []
    try:
        client = TavilyClient(api_key=api_key)
        response = client.search(
            query=query.strip() + " agriculture India",
            search_depth="basic",
            max_results=max(10, max_results * 3),
            topic="general",
            include_domains=TRUSTED_DOMAINS,
        )
        for result in response.get("results", []):
            url = result.get("url", "")
            if not is_trusted_source(url):
                continue
            results_list.append({
                "title": result.get("title", ""),
                "url": url,
                "content": result.get("content", ""),
            })
            if len(results_list) >= max_results:
                break
    except Exception as error:
        print(f"[AgriSathi Web Search Error] {error}")
    return results_list

if __name__ == "__main__":
    print(get_weather_forecast("Belagavi", forecast_days=3))
