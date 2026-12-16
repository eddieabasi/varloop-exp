"""Synthetic long-context planted-fact dataset for the varloop experiment.

Each example = filler paragraphs (no digits, no overlap with fact values) + 3-5 planted
facts (types: code / date / number / name) + near-miss decoy sentences that mention the
same entities but carry no value + a question needing 1 (single) or 2 (multi) facts.

Values come from small closed vocabularies (K per type) so that linear probes have a
finite label space. Output: JSONL, one example per line.

    python make_dataset.py --n 40 --out data/dataset.jsonl --seed 0
"""
import argparse, json, os, random

K = 6  # values per type (probe label space = 4 types x K = 24 joint labels)
VOCAB = {
    "code": ["AMBER-417", "COBALT-902", "JADE-358", "ONYX-126", "SABLE-784", "TOPAZ-640"],
    "date": ["March 4, 2031", "July 19, 2029", "November 2, 2033", "January 27, 2030",
             "August 8, 2032", "May 15, 2028"],
    "number": ["4,712", "18,305", "907", "66,240", "2,581", "31,096"],
    "name": ["Marguerite Okonkwo", "Teodor Valsamis", "Ingrid Halvorsen", "Ravi Menezes",
             "Saoirse Delacroix", "Anselm Kowalczyk"],
}
TYPES = list(VOCAB)  # joint label id = TYPES.index(type) * K + value_index

FACT_T = {  # (statement, decoy, question)
    "code": ("The access code for the {e} storage room is {v}.",
             "The {e} storage room was repainted last spring.",
             "What is the access code for the {e} storage room?"),
    "date": ("The {e} inspection is scheduled for {v}.",
             "The {e} inspection checklist was reprinted on thicker paper.",
             "On what date is the {e} inspection scheduled?"),
    "number": ("The {e} archive holds exactly {v} sealed boxes.",
               "The {e} archive reading room has new lamps.",
               "How many sealed boxes does the {e} archive hold?"),
    "name": ("The person responsible for the {e} audit is {v}.",
             "The {e} audit binder is kept on the second shelf.",
             "Who is responsible for the {e} audit?"),
}
ENTITIES = ["Harbor Street", "Birchwood", "Kestrel Court", "Lindenfield", "Marlowe Yard",
            "Northgate", "Orchard Row", "Pennant Hill", "Quarry Lane", "Rosemont",
            "Stonebridge", "Thistledown", "Underhill", "Vesper Park", "Willowmere"]

ADJ = ["old", "quiet", "wide", "narrow", "painted", "worn", "bright", "heavy", "small", "tall"]
THING = ["ladder", "bench", "lantern", "crate", "cart", "tarp", "bicycle", "barrel", "gate", "clock"]
PLACE = ["east wing", "courtyard", "loading dock", "back hallway", "garden shed", "cellar", "terrace"]
DAY = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
WEATHER = ["drizzle", "fog", "a light breeze", "bright sun", "scattered clouds", "steady rain"]
FILLER_T = [
    "The {a} {t} was moved to the {p} on {d} afternoon.",
    "Reports from the morning shift mentioned {w} over the {p}.",
    "A volunteer swept the {p} and stacked the {a} {t} beside the wall.",
    "Nobody could recall who had left the {a} {t} near the {p}.",
    "On {d} the committee discussed whether the {t} should stay in the {p}.",
    "The notes for {d} say only that {w} delayed the walk to the {p}.",
    "Someone suggested repainting the {t}, but the idea was set aside until spring.",
    "The {p} smelled faintly of cedar after {w} the night before.",
    "A short memo described the {a} {t} as 'adequate, if unremarkable'.",
    "By {d} evening the {p} was quiet again, apart from the hum of the lights.",
]
WORDS_PER_TOKEN = 1 / 1.35  # heuristic only; run_experiment.py logs the real token counts


def paragraph(rng):
    s = []
    for _ in range(rng.randint(4, 7)):
        s.append(rng.choice(FILLER_T).format(a=rng.choice(ADJ), t=rng.choice(THING), p=rng.choice(PLACE),
                                             d=rng.choice(DAY), w=rng.choice(WEATHER)))
    return " ".join(s)


def make_example(i, rng):
    target_tokens = rng.choice([1000, 2000, 3000, 4000])
    n_facts = rng.randint(3, 5)
    ents = rng.sample(ENTITIES, n_facts)
    types = [TYPES[j % 4] for j in range(n_facts)]
    rng.shuffle(types)
    used = {t: set() for t in TYPES}
    facts = []
    for e, t in zip(ents, types):
        vi = rng.choice([x for x in range(K) if x not in used[t]])  # distinct within type
        used[t].add(vi)
        v = VOCAB[t][vi]
        facts.append(dict(type=t, entity=e, value=v, vidx=vi, joint=TYPES.index(t) * K + vi,
                          sentence=FACT_T[t][0].format(e=e, v=v)))
    multi = rng.random() < 0.5
    asked = sorted(rng.sample(range(n_facts), 2 if multi else 1))
    for j, f in enumerate(facts):
        f["asked"] = j in asked

    # blocks: filler paragraphs + fact sentences + decoys, fact sentences at random positions
    n_par = max(4, int(target_tokens * WORDS_PER_TOKEN / 60))
    blocks = [paragraph(rng) for _ in range(n_par)]
    inserts = [f["sentence"] for f in facts]
    for f in facts:  # 1-2 decoys per entity (no value)
        inserts += [FACT_T[f["type"]][1].format(e=f["entity"])] * rng.randint(1, 2)
    for s in inserts:
        blocks.insert(rng.randint(0, len(blocks)), s)
    context = "\n\n".join(blocks)

    qs = [FACT_T[facts[j]["type"]][2].format(e=facts[j]["entity"]) for j in asked]
    if len(qs) == 1:
        q = qs[0] + " Answer with the exact value from the document and nothing else."
    else:
        q = ("Answer both questions, giving the exact value from the document for each, one per line.\n"
             + "\n".join(f"({k + 1}) {x}" for k, x in enumerate(qs)))
    user = f"Read the document below.\n\n<document>\n{context}\n</document>\n\n{q}"
    return dict(id=i, target_tokens=target_tokens, user=user, facts=facts, asked=asked,
                gold=[facts[j]["value"] for j in asked], multi=multi)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default="data/dataset.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        for i in range(a.n):
            f.write(json.dumps(make_example(i, rng)) + "\n")
    print(f"wrote {a.n} examples -> {a.out}")
