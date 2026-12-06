import json, random
random.seed(0)
with open("data/smoke_eval.jsonl", "w") as f:
    for i in range(64):
        a, b = random.randint(0, 20), random.randint(0, 20)
        f.write(json.dumps({"text": f"add {a} {b} the answer is {a + b}"}) + "\n")
with open("data/smoke_mc.jsonl", "w") as f:
    for i in range(48):
        a, b = random.randint(0, 9), random.randint(0, 9)
        right = a + b
        wrong = right + random.choice([-2, -1, 1, 2])
        choices = [str(right), str(wrong)]
        random.shuffle(choices)
        f.write(json.dumps({"question": f"add {a} {b}", "choices": choices,
                            "answer": choices.index(str(right))}) + "\n")
print("wrote data/smoke_eval.jsonl and data/smoke_mc.jsonl")
