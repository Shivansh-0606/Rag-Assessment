import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from dotenv import load_dotenv; load_dotenv()
import rag

# (question, expected substring); None means the app should refuse
GOLD = [("How many books can a member borrow?", "6"), ("How long is a loan?", "21"),
        ("What is the maximum fine per book?", "100"), ("Can I eat in a study room?", "not"),
        ("What is the annual membership fee?", None)]
src = "eval-orbit-library"
rag.ingest((pathlib.Path(__file__).parent / "sample.md").read_text(), "Orbit handbook", src)
passed = 0
for q, want in GOLD:
    a = rag.ask(q, src)["answer"]
    ok = a == rag.NO_ANSWER if want is None else want in a.lower()
    passed += ok
    print("PASS" if ok else "FAIL", q, "->", a)
print(f"Success rate: {passed}/{len(GOLD)}")
