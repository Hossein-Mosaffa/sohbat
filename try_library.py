"""Try the Librarian's tools by hand, without a language model.

    uv run try_library.py

Commands:
    search <words>                  search all of Rumi's works
    search masnavi <words>          search one book (masnavi, divan, fihi, majalis)
    read <n>                        read more around shelf passage n
    find <words>                    is this line really Rumi's?
    shelf                           list what is on the shelf
    new                             empty the shelf (a new question)
    exit
"""

from embedder import make_embedder
from library import BOOKS, Library
from retrieval import Retriever


def main():
    print("Loading search models and texts...")
    lib = Library(Retriever(make_embedder()))
    print(__doc__)
    while True:
        try:
            line = input("library> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        cmd, _, rest = line.partition(" ")
        if cmd in ("exit", "quit"):
            break
        elif cmd == "search":
            first, _, words = rest.partition(" ")
            book, query = (first, words) if first in BOOKS and words else ("any", rest)
            print(lib.call("search_rumi", {"query": query, "book": book}))
        elif cmd == "read":
            print(lib.call("read_more", {"passage": rest}))
        elif cmd == "find":
            print(lib.call("find_verse", {"text": rest}))
        elif cmd == "shelf":
            for n, p in enumerate(lib.shelf, 1):
                print(f"[{n}] {p['path']} ({p['first']}-{p['last']} of {p['of']})")
            print(f"{len(lib.shelf)} passages on the shelf")
        elif cmd == "new":
            lib.new_turn()
            print("Shelf emptied.")
        else:
            print("Commands: search, read, find, shelf, new, exit")
        print()


if __name__ == "__main__":
    main()
