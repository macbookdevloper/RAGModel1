import asyncio

from memory import rewrite_question

QUESTIONS = [
    ("List all IVDR rules", "agent", ["ivdr"]),
    ("Which MDR code for stand-alone software?", "agent", ["mdr_code"]),
    ("HIV viral load test class and IVR code", "agent", ["ivdr", "ivdr_code"]),
    ("How often is PSUR updated?", "rag", []),
]


async def main():
    for question, expected_route, expected_domains in QUESTIONS:
        result = await rewrite_question("", [], [], question)
        ok = result["route"] == expected_route and sorted(result["domains"]) == sorted(expected_domains)
        print(f"{'OK  ' if ok else 'DIFF'} {question}")
        print(f"     question={result['question']!r}")
        print(f"     route={result['route']} domains={result['domains']}"
              f"   (expected {expected_route} {expected_domains})\n")


if __name__ == "__main__":
    asyncio.run(main())
