"""Week 8, step 1: the Librarian's tools.

Three tools an agent can call while it thinks about a question:

    search_rumi(query, book)      search Rumi's works (the same reranked search as the app)
    read_more(passage, where)     read more around a passage, or the next/previous section
    find_verse(text)              check whether a line is really in Rumi's works, and where

Everything the agent has seen in one conversation turn goes on a numbered "shelf": [1], [2], ...
The numbers never change during the turn, so the answer can cite them, and the verifier can
check every quote against exactly what the agent read.

Try the tools by hand (no language model):  uv run try_library.py
"""

import json
import re
from pathlib import Path

from text_utils import plain

SECTIONS = Path("data/rumi.jsonl")

BOOKS = {
    "any": None,
    "masnavi": "مثنوی معنوی",
    "divan": "دیوان شمس",
    "fihi": "فیه ما فیه",
    "majalis": "مجالس سبعه",
}
READ_CONTEXT = 15       # lines added on each side when reading more of a long section
SECTION_START = 40      # lines shown from the start of the next (or end of the previous) section
WHOLE_IF_UP_TO = 40     # sections this short are returned whole
MAX_RESULTS = 8


def compact(text: str) -> str:
    """For matching quotes: no diacritics, no half-spaces, no punctuation, single spaces."""
    text = plain(text).replace("\u200c", "")
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# Descriptions are what the model reads to decide when to use a tool, so they explain *when*.
TOOLS = [
    {"type": "function", "function": {
        "name": "search_rumi",
        "description": (
            "Search Rumi's works for passages about a theme, image, story or feeling. Returns the "
            "best passages, each with a shelf number to cite. Search in Persian with Rumi's own "
            "vocabulary for the best results (e.g. «فراق», «نی», «عشق و عقل»); English works too. "
            "Search again with different words if the results do not fit."),
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to look for, in Persian or English."},
            "book": {"type": "string", "enum": list(BOOKS),
                     "description": "Limit to one book: masnavi (stories and teaching), divan "
                                    "(ghazals and rubaiyat), fihi (Fihi Ma Fihi, prose talks), "
                                    "majalis (sermons). Default: any."},
        }, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "read_more",
        "description": (
            "Read more of where a shelf passage comes from. where='around': the whole ghazal, or "
            "the lines around the passage in a long section. where='next': the following section "
            "of the same book (Masnavi stories often continue over several sections; use it to "
            "find how a story ends). where='previous': the section before. Use it BEFORE retelling "
            "any part of a story that is not yet on your shelf."),
        "parameters": {"type": "object", "properties": {
            "passage": {"type": "integer", "description": "The shelf number of the passage."},
            "where": {"type": "string", "enum": ["around", "next", "previous"],
                      "description": "Default: around."},
        }, "required": ["passage"]}}},
    {"type": "function", "function": {
        "name": "find_verse",
        "description": (
            "Check whether a line or saying really appears in Rumi's works, and where. Use it when "
            "the person attributes a saying to Rumi, or before quoting a verse you remember but "
            "have not seen on the shelf. Give the exact words; a distinctive half-line is enough."),
        "parameters": {"type": "object", "properties": {
            "text": {"type": "string", "description": "The words to look for, in Persian."},
        }, "required": ["text"]}}},
]


class Library:
    def __init__(self, retriever):
        self.retriever = retriever
        self.sections = {}
        for line in SECTIONS.open(encoding="utf-8"):
            s = json.loads(line)
            s["lines"] = s["text"].split("\n")
            s["compact_lines"] = [compact(l) for l in s["lines"]]
            self.sections[s["poem_id"]] = s
        self.order = list(self.sections)            # the order of the books, as in Ganjoor
        self.position = {pid: i for i, pid in enumerate(self.order)}
        self.shelf: list[dict] = []

    # ---- the shelf -------------------------------------------------------------------------

    def new_turn(self):
        """Empty the shelf before each new question."""
        self.shelf = []

    def _put(self, passage: dict) -> int:
        """Put a passage on the shelf (once) and return its number."""
        self.last_was_new = True
        for n, p in enumerate(self.shelf, 1):
            if (p["poem_id"], p["first"], p["last"]) == (passage["poem_id"], passage["first"],
                                                        passage["last"]):
                self.last_was_new = False
                return n
        self.shelf.append(passage)
        return len(self.shelf)

    def _continue_hint(self, n: int) -> str:
        """Tell the model where it now is, so it reads on from the right passage."""
        seen = "" if self.last_was_new else f"(This was already on your shelf as [{n}].) "
        return (f"\n\n{seen}To read on, call read_more with passage={n}, where='next'; "
                f"to go back, passage={n}, where='previous'.")

    def _show(self, n: int) -> str:
        p = self.shelf[n - 1]
        unit = "paragraphs" if p["kind"] == "prose" else "beyts"
        return f"[{n}] {p['path']} ({unit} {p['first']}-{p['last']} of {p['of']})\n{p['text']}"

    # ---- the tools -------------------------------------------------------------------------

    def search_rumi(self, query: str, book: str = "any", k: int = 5) -> str:
        want = BOOKS.get(book or "any")
        k = max(1, min(int(k), MAX_RESULTS))
        # with a book filter, search wider and keep only that book
        hits = self.retriever.search(query, k=20 if want else k, mode="rerank")
        if want:
            hits = [h for h in hits if h["book"] == want][:k]
        if not hits:
            return f"No passages found in {book} for: {query}. Try other words or book='any'."
        numbers = [self._put({key: h[key] for key in ("chunk_id", "poem_id", "book", "path", "url",
                                                      "kind", "first", "last", "of", "text")})
                   for h in hits]
        return "\n\n".join(self._show(n) for n in numbers)

    def _section_part(self, sec: dict, first: int, last: int) -> int:
        return self._put({"chunk_id": f"{sec['poem_id']}:{first}-{last}", "poem_id": sec["poem_id"],
                          "book": sec["book"], "path": sec["path"], "url": sec["url"],
                          "kind": sec["kind"], "first": first, "last": last,
                          "of": len(sec["lines"]), "text": "\n".join(sec["lines"][first - 1:last])})

    def read_more(self, passage: int, where: str = "around") -> str:
        if not 1 <= int(passage) <= len(self.shelf):
            return f"There is no passage [{passage}] on the shelf (it has {len(self.shelf)})."
        p = self.shelf[int(passage) - 1]
        if where in ("next", "previous"):
            i = self.position[p["poem_id"]] + (1 if where == "next" else -1)
            if not 0 <= i < len(self.order) or self.sections[self.order[i]]["book"] != p["book"]:
                return f"There is no {where} section in this book."
            sec = self.sections[self.order[i]]
            total = len(sec["lines"])
            first, last = ((1, min(total, SECTION_START)) if where == "next"
                           else (max(1, total - SECTION_START + 1), total))
            n = self._section_part(sec, first, last)
            return self._show(n) + self._continue_hint(n)
        sec = self.sections[p["poem_id"]]
        total = len(sec["lines"])
        if total <= WHOLE_IF_UP_TO:
            first, last = 1, total
        else:
            first, last = max(1, p["first"] - READ_CONTEXT), min(total, p["last"] + READ_CONTEXT)
        if (first, last) == (p["first"], p["last"]):
            return f"[{passage}] is already the whole {('section' if p['kind'] == 'prose' else 'poem')}."
        n = self._section_part(sec, first, last)
        return self._show(n) + self._continue_hint(n)

    def find_verse(self, text: str, limit: int = 5) -> str:
        # a beyt is two hemistichs: each must be found, on the same line
        parts = [compact(h) for h in re.split(r"[/|\n]", text)]
        parts = [h for h in parts if len(h.split()) >= 2] or [compact(text)]
        if not parts[0]:
            return "Give the words to look for."
        found = []
        for sec in self.sections.values():
            for i, line in enumerate(sec["compact_lines"]):
                if all(h in line for h in parts):
                    found.append((sec, i + 1))
                    if len(found) >= limit:
                        break
            if len(found) >= limit:
                break
        if not found:
            return ("NOT FOUND: these words do not appear in Rumi's works in Ganjoor (Masnavi, "
                    "Divan-e Shams, Fihi Ma Fihi, Majalis-e Sab'a). It may be a paraphrase, a "
                    "different spelling, or a saying wrongly attributed to Rumi. If you are not "
                    "sure, try a shorter distinctive part.")
        out = []
        for sec, line_no in found:
            first, last = max(1, line_no - 1), min(len(sec["lines"]), line_no + 1)
            n = self._put({"chunk_id": f"{sec['poem_id']}:{first}-{last}", "poem_id": sec["poem_id"],
                           "book": sec["book"], "path": sec["path"], "url": sec["url"],
                           "kind": sec["kind"], "first": first, "last": last,
                           "of": len(sec["lines"]),
                           "text": "\n".join(sec["lines"][first - 1:last])})
            out.append(f"FOUND at line {line_no}:\n" + self._show(n))
        return "\n\n".join(out)

    # ---- for the agent loop -----------------------------------------------------------------

    def call(self, name: str, arguments: str | dict) -> str:
        """Run a tool by name with the JSON arguments the model sent. Errors become messages
        the model can read and react to, instead of crashing the conversation."""
        try:
            args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
            if name == "search_rumi":
                return self.search_rumi(args["query"], args.get("book", "any"))
            if name == "read_more":
                return self.read_more(args["passage"], args.get("where", "around"))
            if name == "find_verse":
                return self.find_verse(args["text"])
            return f"Unknown tool: {name}"
        except Exception as e:
            return f"Tool error ({type(e).__name__}): {e}"
