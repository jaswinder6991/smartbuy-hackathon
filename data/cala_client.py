"""
Cala.ai API client — full endpoint coverage.
Endpoints used:
  POST /v1/knowledge/search    — NL question → markdown answer + citations
  POST /v1/knowledge/query     — Cala QL → structured JSON rows
  GET  /v1/entities            — fuzzy name search
  POST /v1/entities/{id}       — full entity profile (properties, relationships, observations)
  GET  /v1/entities/{id}/introspection — field schema for an entity
"""
import os
from typing import Any

import httpx

CALA_BASE = "https://api.cala.ai/v1"


class CalaClient:
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.getenv("CALA_API_KEY", "")
        self.headers = {
            "X-API-KEY": self.api_key,
            "Content-Type": "application/json",
        }

    def is_configured(self) -> bool:
        return bool(self.api_key)

    # ── Knowledge endpoints ───────────────────────────────────────────────────

    def search(self, query: str, return_entities: bool = True) -> dict:
        """NL question → markdown answer with citations."""
        try:
            r = httpx.post(
                f"{CALA_BASE}/knowledge/search",
                headers=self.headers,
                json={"input": query, "return_entities": return_entities},
                timeout=90,
            )
            r.raise_for_status()
            return r.json()
        except Exception as e:
            return {"error": str(e)}

    def query(self, cala_ql: str, return_entities: bool = True) -> dict:
        """Cala QL structured query → typed JSON rows."""
        try:
            r = httpx.post(
                f"{CALA_BASE}/knowledge/query",
                headers=self.headers,
                json={"input": cala_ql, "return_entities": return_entities},
                timeout=90,
            )
            r.raise_for_status()
            return r.json()
        except Exception as e:
            return {"error": str(e), "results": []}

    # ── Entity endpoints ──────────────────────────────────────────────────────

    def find_entity(self, name: str, entity_types: list[str] | None = None, limit: int = 5) -> list[dict]:
        """Fuzzy name search. Returns list of {id, name, entity_type, description}."""
        try:
            params: dict[str, Any] = {"name": name, "limit": limit}
            if entity_types:
                params["entity_types"] = ",".join(entity_types)
            r = httpx.get(
                f"{CALA_BASE}/entities",
                headers=self.headers,
                params=params,
                timeout=15,
            )
            r.raise_for_status()
            data = r.json()
            # API wraps results in {"entities": [...]}
            if isinstance(data, dict):
                return data.get("entities", [])
            return data if isinstance(data, list) else []
        except Exception as e:
            return [{"error": str(e)}]

    def get_entity(
        self,
        entity_id: str,
        properties: list[str] | None = None,
        outgoing_rel: str | None = None,
        incoming_rel: str | None = None,
        rel_limit: int = 20,
        observation_types: list[str] | None = None,
    ) -> dict:
        """
        Full entity profile.
        Returns properties, relationships (outgoing + incoming), numerical_observations.
        """
        body: dict[str, Any] = {}

        if properties:
            body["properties"] = properties

        if outgoing_rel or incoming_rel:
            body["relationships"] = {}
            if outgoing_rel:
                body["relationships"]["outgoing"] = {"type": outgoing_rel, "limit": rel_limit}
            if incoming_rel:
                body["relationships"]["incoming"] = {"type": incoming_rel, "limit": rel_limit}

        if observation_types:
            body["numerical_observations"] = {"observation_type": observation_types}

        try:
            r = httpx.post(
                f"{CALA_BASE}/entities/{entity_id}",
                headers=self.headers,
                json=body or None,
                timeout=20,
            )
            r.raise_for_status()
            return r.json()
        except Exception as e:
            return {"error": str(e)}

    def introspect_entity(self, entity_id: str) -> dict:
        """Get the full field/relationship schema for an entity."""
        try:
            r = httpx.get(
                f"{CALA_BASE}/entities/{entity_id}/introspection",
                headers=self.headers,
                timeout=15,
            )
            r.raise_for_status()
            return r.json()
        except Exception as e:
            return {"error": str(e)}

    # ── Convenience methods ───────────────────────────────────────────────────

    def get_commodity_news(self, commodity: str) -> str | None:
        """Recent news/analysis for a commodity. Returns markdown."""
        queries = {
            "aluminium": "aluminium aluminum price outlook supply demand 2025 LME",
            "pet": "PET plastic resin price outlook PTA MEG oil 2025",
            "energy": "natural gas electricity TTF European energy price 2025",
            "barley": "barley malting price crop harvest European supply 2025",
        }
        q = queries.get(commodity)
        if not q:
            return None
        result = self.search(q)
        if "error" in result:
            return None
        for key in ["content", "answer", "text", "result", "response"]:
            if result.get(key):
                return str(result[key])
        return str(result) if result else None

    def get_commodity_entity(self, commodity: str) -> dict | None:
        """
        Find the Cala entity for a commodity, then fetch its full profile
        including relationships and numerical observations.
        """
        search_names = {
            "aluminium": ["Aluminium", "Aluminum", "LME Aluminium"],
            "barley":    ["Barley", "Malting Barley", "Feed Barley"],
            "energy":    ["Natural Gas", "TTF Natural Gas", "European Natural Gas"],
            "pet":       ["PET", "Polyethylene Terephthalate", "Crude Oil"],
        }
        names = search_names.get(commodity, [commodity.capitalize()])

        for name in names:
            results = self.find_entity(name, entity_types=["Commodity", "Future", "MacroIndicator"])
            if results and "error" not in results[0]:
                entity = results[0]
                # Fetch full profile
                profile = self.get_entity(
                    entity["id"],
                    outgoing_rel=None,   # get all
                    incoming_rel=None,
                    rel_limit=30,
                )
                if "error" not in profile:
                    return profile
        return None

    def fetch_entity_cluster(self, commodity: str) -> dict:
        """
        Fetch all findable Cala entities for a commodity and related terms.
        Returns {entities: [...], gaps: [...]} where each entity has id/name/entity_type/properties.
        Gracefully handles 500s and missing relationship data.
        """
        search_terms: dict[str, list[str]] = {
            "barley":    ["Barley", "Wheat", "Malting Barley", "Grain", "Feed Barley"],
            "aluminium": ["Aluminium", "Aluminum", "Bauxite", "LME Aluminium"],
            "energy":    ["Natural Gas", "Crude Oil", "LNG", "Coal", "TTF"],
            "pet":       ["PET resin", "Crude Oil", "PTA", "MEG", "Polyester"],
        }
        terms = search_terms.get(commodity, [commodity.capitalize()])

        seen: set[str] = set()
        entities: list[dict] = []
        gaps: list[str] = []

        for term in terms:
            results = self.find_entity(term, limit=3)
            for e in results:
                if "error" in e or e.get("id") in seen:
                    continue
                seen.add(e["id"])
                # Fetch available properties
                props_body = {"properties": ["name", "category", "description", "target_market"]}
                try:
                    r = httpx.post(
                        f"{CALA_BASE}/entities/{e['id']}",
                        headers=self.headers,
                        json=props_body,
                        timeout=10,
                    )
                    if r.status_code == 200:
                        profile = r.json()
                        e["properties"] = {
                            k: v.get("value") if isinstance(v, dict) else v
                            for k, v in profile.get("properties", {}).items()
                        }
                        e["search_term"] = term
                    else:
                        gaps.append(f"Properties unavailable for {e['name']} (HTTP {r.status_code})")
                except Exception as ex:
                    gaps.append(f"Timeout fetching {e['name']}: {ex}")
                entities.append(e)

        # Note known API gaps
        gaps += [
            "Relationship traversal (MANUFACTURED_BY etc.) returns HTTP 500",
            "Numerical observations (price series) return HTTP 500",
            "Knowledge search (/v1/knowledge/search) frequently times out",
            "No MacroIndicator / PositioningMetric entities found for commodity price drivers",
        ]

        return {"entities": entities, "gaps": gaps}

    def get_related_commodities(self, commodity_name: str) -> list[dict]:
        """
        Search for what drives a commodity price using knowledge search,
        extract entity mentions and return as structured list.
        """
        q = f"What are the main price drivers and related commodities that influence {commodity_name} prices?"
        result = self.search(q, return_entities=True)

        entities = result.get("entities", [])
        content  = result.get("content", "")

        return {
            "entities": entities,
            "summary": content,
        }
