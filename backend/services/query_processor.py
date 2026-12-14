from dataclasses import dataclass
import re
from unicodedata import normalize

PREFIX = re.compile(
    r"^(?:please\s+)?(?:can you\s+|could you\s+)?"
    r"(?:show me|look for|search for|find|locate|detect|count|identify|show)\b[\s,:-]*"
)
LEADING_ALL = re.compile(r"^(?:all(?: of the| the)?|every|each|the)\s+")
SEPARATORS = re.compile(r"[.,;!?&]+|\b(?:and|or)\b")
ARTICLE = re.compile(r"^(?:an?|the)\s+")
COLOR = r"black|white|gray|grey|red|blue|green|yellow|orange|brown|pink|purple"
COMPOUND_COLOR = re.compile(rf"\b({COLOR}) and ({COLOR})(?=\s+[a-z])\b")
ALIASES = {
    "smartphone": ("mobile phone", "smartphone", "cell phone"),
    "water bottle": ("water bottle", "drinking bottle"),
    "laptop": ("laptop", "laptop computer"),
    "person": ("person", "human"),
    "keyboard": ("keyboard", "computer keyboard"),
    "computer mouse": ("computer mouse",),
    "pen": ("pen",),
    "backpack": ("backpack",),
}
QUERY_ALIASES = {**ALIASES, "bottle": ("bottle", "water bottle", "drinking bottle")}


@dataclass(frozen=True)
class SearchQuery:
    original: str
    normalized: str
    phrases: tuple[str, ...]
    synonyms: bool = False

    def prompts(self) -> tuple[tuple[str, str], ...]:
        # Explicit phrases take precedence over aliases from another requested phrase.
        if not self.synonyms:
            return tuple((phrase, phrase) for phrase in self.phrases)
        prompts = {}
        for phrase in self.phrases:
            prompts.setdefault(phrase_key(phrase), (phrase, phrase))
        for phrase in self.phrases:
            for alias in QUERY_ALIASES.get(category_key(phrase), ()):
                prompts.setdefault(alias, (alias, phrase))
        return tuple(prompts.values())

    def matched_phrase(self, label: str) -> str | None:
        key = phrase_key(label)
        matches = [phrase for phrase in self.phrases if phrase_key(phrase) == key]
        if len(matches) == 1:
            return matches[0]
        if not matches and self.synonyms:
            return next((requested for prompt, requested in self.prompts() if phrase_key(prompt) == key), None)
        return None


def phrase_key(text: str) -> str:
    return ARTICLE.sub("", " ".join(text.casefold().split())).strip()


def category_key(text: str) -> str:
    key = phrase_key(text)
    return next((category for category, aliases in ALIASES.items() if key in aliases), key)


def prepare_query(text: str, *, synonyms: bool = False) -> SearchQuery:
    if not isinstance(text, str) or not text.strip() or len(text) > 512:
        raise ValueError("Search query must contain 1–512 characters.")
    normalized = " ".join(normalize("NFKC", text).lower().split())
    normalized = COMPOUND_COLOR.sub(lambda match: f"{match[1]}\x1f{match[2]}", normalized)
    phrases = []
    for part in SEPARATORS.split(normalized):
        part = PREFIX.sub("", part.strip().replace("\x1f", " and "))
        part = LEADING_ALL.sub("", part.strip())
        phrase = " ".join(re.sub(r"[^\w\s'’-]|_", " ", part).split()).strip(" -'’")
        if any(char.isalpha() for char in phrase) and phrase_key(phrase) not in {
            "", "a", "an", "the", "all", "each", "every", "please", "me"
        }:
            phrases.append(phrase)
    unique = tuple(dict.fromkeys(phrases))
    if not unique or len(unique) > 12:
        raise ValueError("Enter between 1 and 12 object descriptions.")
    return SearchQuery(text, ". ".join(unique) + ".", unique, synonyms)
