"""Issuer resolution built from the vertical manifest.

Replaces hardcoded alias/display tables: the manifest's ``issuing_entities``
supply canonical ids, display labels, exact aliases, and free-text match
tokens. Resolution mirrors the original engine behavior:

  1. exact alias (or label / id) match, case-insensitive
  2. already-canonical agent id (starts with a declared agent type + "_")
  3. free-text token containment
"""

from __future__ import annotations

from .manifest import VerticalManifest


class IssuerResolver:
    def __init__(self, manifest: VerticalManifest):
        self._alias_to_id: dict[str, str] = {}
        self._id_to_label: dict[str, str] = {}
        self._token_to_id: list[tuple[str, str]] = []
        self._type_prefixes = tuple(f"{t}_" for t in manifest.agent_types)

        for ent in manifest.issuing_entities:
            self._id_to_label[ent.id] = ent.label
            self._alias_to_id[ent.id.upper()] = ent.id
            self._alias_to_id[ent.label.upper()] = ent.id
            for alias in ent.aliases:
                self._alias_to_id[alias.strip().upper()] = ent.id
            for token in ent.match_tokens:
                self._token_to_id.append((token.strip().upper(), ent.id))

    def resolve(self, issuing_entity: str) -> str:
        """Map a user-supplied issuer string to a canonical id. Empty if unknown."""
        if not issuing_entity:
            return ""
        key = issuing_entity.strip().upper()
        if key in self._alias_to_id:
            return self._alias_to_id[key]
        raw = issuing_entity.strip()
        # Already a canonical agent id?
        if raw.startswith(self._type_prefixes):
            return raw
        # Free-text fallback: substring token match.
        for token, ent_id in self._token_to_id:
            if token and token in key:
                return ent_id
        return ""

    def display(self, issuer_id: str) -> str:
        """Human-readable label for an issuer id, or a cleaned-up fallback."""
        if not issuer_id:
            return ""
        if issuer_id in self._id_to_label:
            return self._id_to_label[issuer_id]
        cleaned = issuer_id
        for prefix in self._type_prefixes:
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix):]
                break
        return cleaned.replace("_", " ").upper()

    def labels(self) -> list[str]:
        """All entity display labels (used for rival-line detection in prompts)."""
        return list(self._id_to_label.values())
