"""Text-mode call simulator. You play the retailer.

    .venv/bin/python cli.py R003          # call a specific retailer
    .venv/bin/python cli.py --list        # show today's prioritised call list
    .venv/bin/python cli.py               # call the top retailer on the list

Commands during the call: /order (show cart), /quit
"""
import json
import sys

import anthropic

from config import load_env

load_env()

from agent.agent import SalesAgent
from agent.data import DataStore


def main():
    store = DataStore()
    args = sys.argv[1:]
    if args and args[0] == "--list":
        for row in store.call_list()[:20]:
            print(row)
        return
    rid = args[0] if args else store.call_list()[0]["retailer_id"]
    agent = SalesAgent(store, rid, verbose=True)
    r = agent.session.r
    print(f"\n📞 Calling {r['Retailer_Name']} ({rid}), {r['City']} · {r['Preferred_Language']} · distributor {r['Distributor_ID']}\n")
    try:
        first = agent.start()
    except (anthropic.AuthenticationError, TypeError):
        sys.exit("No Anthropic credentials. Set ANTHROPIC_API_KEY (or run `ant auth login`) and retry.")
    if agent.ended and not first:
        print(f"Skipped: {rid} is flagged do-not-call.")
        return
    print(f"AGENT: {first}\n")
    while not agent.ended:
        try:
            said = input("RETAILER: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not said:
            continue
        if said == "/quit":
            break
        if said == "/order":
            print(json.dumps(agent.session._summary(), indent=1, ensure_ascii=False))
            continue
        print(f"AGENT: {agent.respond(said)}\n")
    log = agent.session.call_log()
    print("\n=== CALL RECORD ===")
    print(json.dumps(log, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
