from typing import Any, Dict, List, Optional

import httpx


class WikidataService:
    WIKIDATA_SPARQL_URL = "https://query.wikidata.org/sparql"

    def __init__(self):
        self.headers = {
            "User-Agent": "NextTrack/1.0 (https://github.com/ceoehis/nexttrack; your-email@example.com)",
            "Accept": "application/sparql-results+json",
        }

    async def get_artist_info(self, artist_name: str) -> Dict[str, Any]:
        """Fetch artist biographical info and genres from Wikidata."""
        query = f"""
        SELECT ?artist ?artistLabel ?genreLabel ?birthDate ?countryLabel WHERE {{
          ?artist wdt:P31 q:Q5; # Instance of human
                  wdt:P106 q:Q639669; # Occupation: musician
                  rdfs:label "{artist_name}"@en.
          OPTIONAL {{ ?artist wdt:P136 ?genre. }}
          OPTIONAL {{ ?artist wdt:P569 ?birthDate. }}
          OPTIONAL {{ ?artist wdt:P27 ?country. }}
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "[AUTO_LANGUAGE],en". }}
        }} LIMIT 10
        """
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    self.WIKIDATA_SPARQL_URL,
                    params={"query": query},
                    headers=self.headers,
                    timeout=10.0,
                )
                if response.status_code == 200:
                    data = response.json()
                    results = data.get("results", {}).get("bindings", [])
                    if not results:
                        return {}

                    # Consolidate results
                    artist_info = {
                        "name": artist_name,
                        "genres": list(
                            set(
                                r["genreLabel"]["value"]
                                for r in results
                                if "genreLabel" in r
                            )
                        ),
                        "country": (
                            results[0]["countryLabel"]["value"]
                            if "countryLabel" in results[0]
                            else None
                        ),
                        "birth_date": (
                            results[0]["birthDate"]["value"]
                            if "birthDate" in results[0]
                            else None
                        ),
                    }
                    return artist_info
                return {}
        except Exception as e:
            print(f"Error querying Wikidata for {artist_name}: {e}")
            return {}

    async def get_genre_relationships(self, genre_name: str) -> List[str]:
        """Find related or sub-genres."""
        query = f"""
        SELECT ?relatedLabel WHERE {{
          ?genre rdfs:label "{genre_name}"@en;
                 (wdt:P279|wdt:P361) ?related. # subclass of or part of
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
        }} LIMIT 20
        """
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    self.WIKIDATA_SPARQL_URL,
                    params={"query": query},
                    headers=self.headers,
                    timeout=10.0,
                )
                if response.status_code == 200:
                    data = response.json()
                    return [
                        r["relatedLabel"]["value"]
                        for r in data.get("results", {}).get("bindings", [])
                    ]
                return []
        except Exception as e:
            print(f"Error querying Wikidata genres for {genre_name}: {e}")
            return []
