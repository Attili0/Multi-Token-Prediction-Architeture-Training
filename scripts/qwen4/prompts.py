"""Fixed prompt set shared by every engine: agent/tool use, reasoning, code and Portuguese text."""
from __future__ import annotations

TOOLS = [
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a range of lines from a file in the repository.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "run_tests", "description": "Run the test suite and return the output.",
        "parameters": {"type": "object", "properties": {"filter": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "edit_file", "description": "Replace a range of lines in a file.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"},
            "new_text": {"type": "string"}}, "required": ["path", "start_line", "end_line", "new_text"]}}},
]

_LOG = """FAILED tests/test_billing.py::test_prorated_invoice - AssertionError: assert 1033 == 1000
  File "billing/invoice.py", line 227, in prorate
    return round(plan.price_cents * days_used / 30)
FAILED tests/test_billing.py::test_february_invoice - AssertionError: assert 933 == 1000
2 failed, 48 passed"""

_SNIPPET = "\n".join(f"{n}  {line}" for n, line in enumerate([
    "class Cache:", "    def __init__(self, ttl):", "        self.ttl = ttl", "        self.data = {}", "",
    "    def get(self, key):", "        item = self.data.get(key)", "        if item is None:",
    "            return None", "        value, stamp = item", "        if time.time() - stamp > self.ttl:",
    "            del self.data[key]", "        return value", "",
    "    def put(self, key, value):", "        self.data[key] = (value, time.time)"], start=200))

PROMPTS: list[dict] = [
    {"id": "agent_billing", "kind": "agent", "tools": True,
     "text": "The test suite is failing with this output. Find the cause and fix it.\n\n" + _LOG},
    {"id": "agent_cache", "kind": "agent", "tools": True,
     "text": "Users report that our cache returns expired values and sometimes crashes with a TypeError. Here are "
             "lines 200-215 of cache.py:\n\n" + _SNIPPET + "\n\nInvestigate (read more of the file if needed) and fix."},
    {"id": "agent_pt", "kind": "agent", "tools": True,
     "text": "O relatório mensal está somando algumas vendas duas vezes. O código está em relatorio/soma.py, por volta "
             "das linhas 215 a 235. Leia o arquivo, explique o problema e corrija."},
    {"id": "agent_refactor", "kind": "agent", "tools": True,
     "text": "Rename the function `get_usr` to `get_user` everywhere in the repository without breaking any test. "
             "You can only use the tools provided, and you do not know the file list yet."},
    {"id": "logic_houses", "kind": "reasoning",
     "text": "Five people (Ana, Bruno, Carla, Diego, Elisa) live on floors 1-5, one each. Ana lives above Bruno. Carla "
             "does not live on floor 1 or 5. Diego lives immediately below Carla. Elisa lives above Ana. Bruno does not "
             "live on floor 1. Who lives on each floor? Check that your answer satisfies every clue."},
    {"id": "math_count", "kind": "reasoning",
     "text": "How many integers between 1 and 10000 are divisible by 3 or 5 but not by 7? Show how you verify it."},
    {"id": "math_probability", "kind": "reasoning",
     "text": "A fair coin is flipped until two heads appear in a row. What is the expected number of flips? Derive it "
             "in two different ways and confirm that they agree."},
    {"id": "puzzle_impossible", "kind": "reasoning",
     "text": "Find a positive integer n such that n squared leaves remainder 3 when divided by 4. Be thorough."},
    {"id": "code_lru", "kind": "code",
     "text": "Write a thread-safe LRU cache in Python with per-entry TTL, with tests. Think about edge cases first."},
    {"id": "code_parser", "kind": "code",
     "text": "Write a function that evaluates arithmetic expressions with + - * / and parentheses without using eval. "
             "Handle unary minus and report syntax errors with the position."},
    {"id": "code_sql", "kind": "code",
     "text": "Given tables orders(id, customer_id, created_at, total) and customers(id, name, country), write SQL that "
             "returns, per country, the customer with the highest total spend in each of the last 3 months."},
    {"id": "code_debug", "kind": "code",
     "text": "This binary search sometimes loops forever. Why, and how do you fix it?\n\n"
             "def search(a, x):\n    lo, hi = 0, len(a) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n"
             "        if a[mid] < x:\n            lo = mid\n        else:\n            hi = mid\n    return lo"},
    {"id": "pt_explain", "kind": "portuguese",
     "text": "Explique, em português, como funciona a decodificação especulativa em modelos de linguagem e por que "
             "ela não muda a resposta do modelo principal."},
    {"id": "pt_plan", "kind": "portuguese",
     "text": "Monte um plano de estudos de 8 semanas para aprender CUDA partindo de C++ intermediário, com um "
             "exercício prático por semana."},
    {"id": "pt_compare", "kind": "portuguese",
     "text": "Quais são as duas principais formas de dividir um modelo entre duas placas de vídeo? Compare vantagens "
             "e desvantagens de cada uma."},
    {"id": "pt_riddle", "kind": "portuguese",
     "text": "Tenho um balde de 7 litros e um de 5 litros, sem marcações. Como medir exatamente 4 litros? Mostre os "
             "passos e confira cada um."},
]
