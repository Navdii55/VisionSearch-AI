from dataclasses import dataclass, replace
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
RELATION = re.compile(
    r"\s+(?:(?:to the |on the )?(left of|right of)|(above|below|near|beside|between|inside|overlapping|"
    r"larger than|smaller than))\s+"
)
EXCLUSION = re.compile(r"\s+(?:except(?: for)?|excluding|but not)\s+")
UNSUPPORTED = re.compile(
    r"\b(?:behind|in front of|underneath|touching|farthest|nearest|closest|at least|at most|exactly|"
    r"without|not|with|whose|that|which|where|shaped|striped|transparent|metallic|"
    r"on top of|on the(?! (?:left|right) of)|under|outside|around|within|in the|next to|attached to|in contact with|"
    r"bigger than|the same size|more than|less than|meters?|centimeters?|inches?|feet)\b"
)
COLOR_PREFIX = re.compile(rf"^({COLOR})(?: and ({COLOR}))?\s+")


@dataclass(frozen=True)
class ObjectSpec:
    category: str
    colors: tuple[str, ...] = ()


@dataclass(frozen=True)
class SearchPlan:
    targets: tuple[ObjectSpec, ...]
    references: tuple[ObjectSpec, ...] = ()
    relation: str | None = None
    count: bool = False
    rank: str | None = None
    exclude: ObjectSpec | None = None
    unsupported: tuple[str, ...] = ()

@dataclass(frozen=True)
class SearchQuery:
    original: str
    normalized: str
    phrases: tuple[str, ...]
    synonyms: bool = False
    plan: SearchPlan | None = None

    def detector_query(self):
        if not self.plan or not self.plan.targets:
            return self
        prompts = tuple(dict.fromkeys(f"a {item.category}" for item in (*self.plan.targets, *self.plan.references)))
        return replace(self, normalized=". ".join(prompts) + ".", phrases=prompts, plan=None)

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


def _object(text):
    text = re.sub(r"^(?:(?:an?|all|the|visible)\s+)+", "", text.strip())
    match = COLOR_PREFIX.match(text)
    colors = tuple(color.replace("gray", "grey") for color in match.groups() if color) if match else ()
    text = text[match.end():] if match else text
    noun = re.sub(r"\s+(?:are\s+|is\s+)?visible$", "", text).strip()
    if noun.endswith("bottles") or noun.endswith("laptops") or noun.endswith("phones"):
        noun = noun[:-1]
    elif noun.endswith(("buses", "boxes", "glasses", "watches", "dishes")):
        noun = noun[:-2]
    elif noun.endswith("ies") and len(noun) > 4:
        noun = noun[:-3] + "y"
    elif noun.endswith("s") and not noun.endswith(("ss", "us", "is")):
        noun = noun[:-1]
    noun = {"phone": "mobile phone", "people": "person", "mice": "mouse", "children": "child"}.get(noun, noun)
    return ObjectSpec(noun, colors)


def _plan(text, legacy_phrases):
    text = text.strip(" .!?")
    count = bool(re.match(r"^(?:how many|count)\b", text))
    body = re.sub(r"^how many\s+", "", PREFIX.sub("", text))
    body = re.sub(r"\s+are\s+(?:visible|there)$", "", body)
    exclusion = EXCLUSION.split(body, maxsplit=1)
    body = exclusion[0]
    head, *tail = RELATION.split(body, maxsplit=1)
    rank_match = re.match(r"^(?:the\s+)?(largest|smallest)\s+", head)
    rank = rank_match[1] if rank_match else None
    if rank_match:
        head = head[rank_match.end():]
    unsupported = []
    refs = ()
    relation = None
    if tail:
        left, other, reference = tail
        relation = left or other
        if RELATION.search(reference):
            unsupported.append("multiple relationships")
        if relation == "between":
            if reference.startswith("two "):
                refs = (_object(reference[4:]),) * 2
            else:
                parts = re.split(r"\s+and\s+", COMPOUND_COLOR.sub(
                    lambda m: f"{m[1]}\x1f{m[2]}", reference))
                refs = tuple(_object(part.replace("\x1f", " and ")) for part in parts)
            if len(refs) != 2:
                unsupported.append("between requires two references")
        else:
            refs = (_object(reference),)
    if not tail and not rank and len(exclusion) == 1 and not count:
        targets = tuple(_object(phrase) for phrase in legacy_phrases)
    else:
        head = COMPOUND_COLOR.sub(lambda m: f"{m[1]}\x1f{m[2]}", head)
        targets = tuple(_object(part.replace("\x1f", " and ")) for part in SEPARATORS.split(head))
    excluded = _object(exclusion[1]) if len(exclusion) == 2 else None
    if excluded and excluded.category in {"one", "ones"} and len(targets) == 1 and excluded.colors:
        excluded = replace(excluded, category=targets[0].category)
    if excluded and (excluded.category in {"one", "ones"} or EXCLUSION.search(exclusion[1])
                     or RELATION.search(exclusion[1])):
        unsupported.append("ambiguous or compound exclusion")
    if relation and (len(targets) != 1 or any(re.search(r"\b(?:and|or)\b", ref.category) for ref in refs)):
        unsupported.append("compound spatial query")
    if re.search(r"\bor\b", body) and (relation or rank or excluded or any(item.colors for item in targets)):
        unsupported.append("conditional alternatives")
    unsupported.extend(match[0] for match in UNSUPPORTED.finditer(text))
    dangling = RELATION.search(body + " ")
    if dangling and dangling.end() == len(body) + 1:
        unsupported.append("missing spatial reference")
    if not (count or relation or rank or excluded or unsupported or any(item.colors for item in targets)):
        return None
    if any(not item.category or not any(char.isalpha() for char in item.category)
           for item in (*targets, *refs, *((excluded,) if excluded else ()))):
        unsupported.append("missing object description")
    return SearchPlan(targets, refs, relation, count, rank, excluded, tuple(dict.fromkeys(unsupported)))


def prepare_query(text: str, *, synonyms: bool = False) -> SearchQuery:
    if not isinstance(text, str) or not text.strip() or len(text) > 512:
        raise ValueError("Search query must contain 1–512 characters.")
    normalized = " ".join(normalize("NFKC", text).lower().split())
    original_normalized = normalized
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
    return SearchQuery(text, ". ".join(unique) + ".", unique, synonyms, _plan(original_normalized, unique))
