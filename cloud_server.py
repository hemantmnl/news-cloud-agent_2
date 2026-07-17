import os, time, json
import requests
from fastmcp import FastMCP
from fastmcp.server.auth.providers.jwt import StaticTokenVerifier
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

SECRET_TOKEN = os.environ["MCP_SECRET_TOKEN"]
verifier = StaticTokenVerifier(
    tokens={SECRET_TOKEN: {"client_id": "local-agent", "scopes": ["use:tools"]}},
    required_scopes=["use:tools"],
)

port = int(os.environ.get("PORT", 8000))
mcp = FastMCP(name="FoodProductAgent", auth=verifier)
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

HEADERS = {"User-Agent": "LearningAgent/1.0 (educational project)"}

@mcp.tool()
def search_food_products(query: str, max_results: int = 5) -> str:
    """Search real food products by name/brand using Open Food Facts.
    Returns JSON list of {"barcode": str, "name": str, "brand": str,
    "nutriscore": str, "categories": str}."""
    max_results = max(1, min(max_results, 15))
    resp = requests.get(
        "https://world.openfoodfacts.org/api/v2/search",
        params={
            "search_terms": query,
            "page_size": max_results,
            "fields": "code,product_name,brands,nutriscore_grade,categories",
        },
        headers=HEADERS, timeout=8,
    )
    resp.raise_for_status()
    products = resp.json().get("products", [])

    result = [
        {
            "barcode": p.get("code"),
            "name": p.get("product_name") or "Unknown",
            "brand": p.get("brands") or "Unknown",
            "nutriscore": (p.get("nutriscore_grade") or "unrated").upper(),
            "categories": p.get("categories") or "Unknown",
        }
        for p in products if p.get("product_name")
    ]
    return json.dumps(result) if result else json.dumps({"error": f"No products found for '{query}'"})

@mcp.tool()
def get_product_details(barcode: str) -> str:
    """Get full real details for a specific product by barcode.
    Returns JSON with name, brand, nutriscore, ingredients, and nutrition per 100g."""
    resp = requests.get(f"https://world.openfoodfacts.org/api/v2/product/{barcode}.json",
                         headers=HEADERS, timeout=8)
    resp.raise_for_status()
    data = resp.json()
    if data.get("status") != 1:
        return json.dumps({"error": f"No product found for barcode {barcode}"})

    p = data["product"]
    nutrients = p.get("nutriments", {})
    return json.dumps({
        "name": p.get("product_name") or "Unknown",
        "brand": p.get("brands") or "Unknown",
        "nutriscore": (p.get("nutriscore_grade") or "unrated").upper(),
        "ingredients": p.get("ingredients_text") or "Not listed",
        "energy_kcal_per_100g": nutrients.get("energy-kcal_100g"),
        "sugar_g_per_100g": nutrients.get("sugars_100g"),
        "fat_g_per_100g": nutrients.get("fat_100g"),
    })

@mcp.tool()
def compare_products(barcode_1: str, barcode_2: str) -> str:
    """Compare two real products by barcode on nutrition. Returns JSON
    with both products' key stats and which has less sugar/fewer calories."""
    def fetch(code):
        r = requests.get(f"https://world.openfoodfacts.org/api/v2/product/{code}.json",
                          headers=HEADERS, timeout=8)
        d = r.json()
        if d.get("status") != 1:
            return None
        p, n = d["product"], d["product"].get("nutriments", {})
        return {"name": p.get("product_name") or code, "sugar": n.get("sugars_100g"), "kcal": n.get("energy-kcal_100g")}

    p1, p2 = fetch(barcode_1), fetch(barcode_2)
    if not p1 or not p2:
        return json.dumps({"error": "One or both barcodes not found"})

    return json.dumps({
        "product_1": p1, "product_2": p2,
        "lower_sugar": p1["name"] if (p1["sugar"] or 999) < (p2["sugar"] or 999) else p2["name"],
        "lower_calorie": p1["name"] if (p1["kcal"] or 9999) < (p2["kcal"] or 9999) else p2["name"],
    })

# --- Cost guard for the AI tool ---
_call_log = []
def _check_rate_limit():
    now = time.time()
    _call_log[:] = [t for t in _call_log if now - t < 3600]
    if len(_call_log) >= 20:
        raise Exception("Rate limit exceeded")
    _call_log.append(now)

@mcp.tool()
def recommend_healthier_option(query: str) -> str:
    """Search real products for a query and use AI to recommend the
    healthiest option based on real nutriscore/sugar/calorie data."""
    resp = requests.get(
        "https://world.openfoodfacts.org/api/v2/search",
        params={"search_terms": query, "page_size": 8,
                "fields": "product_name,brands,nutriscore_grade,nutriments"},
        headers=HEADERS, timeout=8,
    )
    products = resp.json().get("products", [])
    if not products:
        return f"No products found for '{query}'"
    _check_rate_limit()

    data = "\n".join(
        f"- {p.get('product_name')}: nutriscore {(p.get('nutriscore_grade') or '?').upper()}, "
        f"sugar {p.get('nutriments', {}).get('sugars_100g', '?')}g/100g"
        for p in products if p.get("product_name")
    )
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content":
            f"Real products for '{query}':\n{data}\n\n"
            "Recommend the healthiest option and explain why in 2-3 sentences, "
            "based on the actual nutriscore and sugar data shown."}],
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    mcp.run(transport="http", host="0.0.0.0", port=port)