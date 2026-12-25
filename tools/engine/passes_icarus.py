"""Check passes of several tokens in rtl/decode2 with Icarus Verilog. Slower than cosim.py, and independent of it.

    python tools/engine/passes_icarus.py --plan mixed --steps 16 --seed 1
    python tools/engine/passes_icarus.py --plan full --tokens 3 --flash ddr --steps 6
    python tools/engine/passes_icarus.py --tiny 1 --plan fuzz --passes 60 --stall 35      # seconds instead of minutes

--tiny SEED cuts a small model (two layers, 32 wide, 37 words) out of the real 260K weights, so that hundreds of passes are cheap.

cosim.py builds a C++ program for every design and keeps its checks in C++. Here the schedule and every check are in Python, and the only
Verilog is the small test bench below. It needs no compiled program of its own, so it also runs where Windows blocks new programs.

The plan is made before the simulation: the engine writes the true text one token at a time, and the passes follow from it.
  full     every pass as large as possible, every guess right
  reject   every pass as large as possible, every guess wrong
  mixed    random sizes, wrong guesses, repeated passes, passes aborted by a reset, a second start during a pass
  fuzz     random tokens. A pass starts anywhere up to the end of what is stored, so it often overwrites; aborts, second starts, any gap
Requests the decoder must refuse come first and last in every plan.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools" / "engine")]
from bundle import bundle_bytes, load_export  # noqa: E402
from cosim import BOARD_CONTEXT, DDR, EXTRA, PROMPT, READER, SOURCES, rtl_parameters  # noqa: E402
from native import Engine  # noqa: E402

BENCH = """`timescale 1ns/1ps
module bench;
  logic clk = 0, rst = 1, drop = 0, start = 0; logic [2:0] count = 0; logic [63:0] tokens = 0; logic [%(pos)d:0] pos = 0;
  logic seek_req, st_ready, busy, done, res_valid, logit_valid, kv_scale_err; logic [31:0] seek_addr;
  logic [15:0] res_token, logit_idx; logic [1:0] logit_slot; logic signed [31:0] res_logit, logit_val;
  logic v; logic [7:0] d;
  always #1 clk = !clk;
  top_decode #(%(parameters)s) dut (.clk, .rst(rst | drop), .start, .count, .pos, .tokens(tokens[%(tokens)d:0]), .seek_req, .seek_addr,
    .st_valid(v), .st_data(d), .st_ready, .busy, .done, .res_valid, .res_token, .res_logit, .logit_valid, .logit_slot, .logit_idx, .logit_val,
    .kv_scale_err);
%(stream)s
  integer plan, c, p, abort_at, poke_at, gap, cycles; logic [63:0] t;
  always @(negedge clk) begin
    if (logit_valid) $display("L %%0d %%0d %%0d", logit_slot, logit_idx, logit_val);
    if (res_valid) $display("R %%0d %%0d", res_token, res_logit);
    if (kv_scale_err) begin $display("FLAG"); $finish; end
  end
  task tick; begin @(negedge clk); #0.1; end endtask       // just after the outputs of this cycle have been printed
  initial begin
    plan = $fopen("%(plan)s", "r");
    repeat (4) tick;
    rst = 0;
    while ($fscanf(plan, "%%d %%d %%h %%d %%d %%d", c, p, t, abort_at, poke_at, gap) == 6) begin
      repeat (gap) tick;
      $display("P");
      count = c[2:0]; pos = p; tokens = t; start = 1;
      tick;
      start = 0; count = 1; pos = (p == 0); tokens = 64'h0002000200020002; cycles = 1;   // a second start would ask for this, which fits
      while (!done && cycles != abort_at && cycles < 80000000) begin start = (cycles == poke_at); tick; cycles = cycles + 1; end
      start = 0;
      if (done) $display("D %%0d", cycles - 1);
      else begin $display("A %%0d", cycles); drop = 1; repeat (4) tick; drop = 0; end
    end
    $display("END");
    $finish;
  end
endmodule
"""
IDEAL = """  logic [7:0] image [%(size)d]; logic [31:0] at = 0;
  initial $readmemh("%(image)s", image);
  logic go = 1;
  assign v = !seek_req && go, d = image[at];
  always @(posedge clk) go <= $urandom_range(99) >= %(stall)d;
  always @(posedge clk) if (seek_req) at <= seek_addr; else if (v && st_ready) at <= at + 1;"""


def tiny_export(seed: int, vocab: int = 37, wide: int = 32, hidden: int = 68, layers: int = 2, kv_heads: int = 2) -> dict:
    """A small model made of random rows and layers of the real 260K one, with two pairs of equal rows so that ties occur."""
    rng, whole, size = np.random.default_rng(seed), load_export("260k"), 8
    groups = (wide + 31) // 32

    def cut(record, rows, columns):
        pick, n = np.sort(rng.permutation(record["weight"].shape[0])[:rows]), (columns + 31) // 32
        part = {k: np.asarray(record[k])[pick][:, :columns if k == "weight" else n].copy() for k in ("weight", "multiplier", "shift")}
        return part | {"qmax": record["qmax"], "groups": np.array([[32 * i for i in range(n)], [min(32 * i + 32, columns) for i in range(n)]])}, pick
    classifier, pick = cut(whole["classifier"], vocab, wide)
    for a, b in ((20, 5), (vocab - 1, 9)):
        for k in ("weight", "multiplier", "shift"):
            classifier[k][a] = classifier[k][b]
    shapes = (("wq", wide, wide), ("wk", kv_heads * size, wide), ("wv", kv_heads * size, wide), ("wo", wide, wide), ("w1", hidden, wide),
              ("w3", hidden, wide), ("w2", wide, hidden))
    return dict(whole) | {
        "config": dict(whole["config"]) | dict(dim=wide, hidden_dim=hidden, n_layers=layers, n_heads=wide // size, n_kv_heads=kv_heads, head_size=size, vocab_size=vocab),
        "classifier": classifier, "embedding": classifier["weight"],
        "embedding_group_multiplier": np.asarray(whole["embedding_group_multiplier"])[pick][:, :groups],
        "embedding_group_shift": np.asarray(whole["embedding_group_shift"])[pick][:, :groups],
        "gamma_att": whole["gamma_att"][:layers, :wide], "gamma_ffn": whole["gamma_ffn"][:layers, :wide], "gamma_final": whole["gamma_final"][:wide],
        "layers": [{name: cut(whole["layers"][int(i)][name], rows, columns)[0] for name, rows, columns in shapes} for i in rng.integers(0, 5, layers)]}


def refused_requests(room: int, context: int) -> list:
    wrong = [(0, 0), *((c, 0) for c in range(room + 1, 8)), *((c, context - c + 1) for c in range(2, room + 1))]
    return [(count, start, [1, 1, 1, 1], 0, []) for count, start in wrong]


def fuzz(engine: Engine, passes: int, room: int, context: int, longest: int, rng: random.Random):
    """Like schedule(), without a text: random tokens at any position up to the end of what the decoder has stored."""
    out, stored, overwritten = [], 0, 0
    for _ in range(passes):
        if rng.random() < 0.1:
            out.append(rng.choice(refused_requests(room, context)))
            continue
        position = stored if rng.random() < 0.6 else rng.randint(max(0, stored - 6), stored)
        if position == context:
            position = rng.choice([0, context - 1, context - room])
        count = min(rng.choice([room, rng.randint(1, room)]), context - position)
        tokens = [rng.randrange(engine.vocab) for _ in range(count)]
        engine.truncate(position)
        expected = [engine.forward([t])[1][0].copy() for t in tokens]
        abort_at = rng.choice([rng.randint(1, 60), rng.randint(1, longest)]) if rng.random() < 0.25 else 0
        overwritten += max(0, min(stored, position + count) - position)
        stored = position if abort_at else position + count          # what an aborted pass wrote does not count
        engine.truncate(stored)
        out.append((count, position, tokens, abort_at, expected))
    return out, sum(len(p[4]) for p in out if not p[3]), overwritten


def schedule(engine: Engine, prompt: list[int], steps: int, most: int, room: int, context: int, plan: str, longest: int, rng: random.Random):
    """The passes to run, as (count, position, tokens, abort_at, expected logits). Refused requests expect none."""
    truth, tokens = [], []
    for position in range(steps):
        tokens.append(prompt[position] if position < len(prompt) else int(np.argmax(truth[-1])))
        truth.append(engine.forward([tokens[-1]])[1][0].copy())
    passes, kept, rejected, position = [], 0, 0, 0
    passes += refused_requests(room, context)
    while position < steps:
        count = min(most, steps - position)
        if plan == "mixed":
            count = rng.randint(1, count)
        given = min(count, len(prompt) - position) if position < len(prompt) else 1
        sent = tokens[position:position + count]
        for i in range(given, count):
            if plan == "reject" or plan == "mixed" and rng.random() < 0.4:
                sent[i] = (sent[i] + rng.randrange(1, engine.vocab)) % engine.vocab
        accepted = 0
        while given + accepted < count and sent[given + accepted] == tokens[position + given + accepted]:
            accepted += 1
        engine.truncate(position)
        expected = [engine.forward([t])[1][0].copy() for t in sent]
        assert all(np.array_equal(expected[i], truth[position + i]) for i in range(given + accepted)), "the engine disagrees with itself"
        if plan == "mixed" and rng.random() < 0.15:
            passes.append((count, position, sent, rng.randint(2, longest), expected))       # aborted, then sent again
        passes.append((count, position, sent, 0, expected))
        if plan == "mixed" and rng.random() < 0.15:
            passes.append((count, position, sent, 0, expected))                             # the reply got lost
        kept, rejected, position = kept + given + accepted, rejected + count - given - accepted, position + given + accepted
    passes += refused_requests(room, context)
    return passes, kept, rejected


def number(text: str) -> int | None:
    return int(text) if text.lstrip("-").isdigit() else None        # None: the hardware gave an unknown value (x)


def compare(passes, output: str, vocab: int) -> tuple[list[str], int, list[int], int]:
    problems = re.findall(r"^(?:CHECK|FLAG|FLASH|ERROR|FATAL).*$", output, re.M)
    blocks = [block.splitlines() for block in output.split("\nEND")[0].split("P\n")[1:]]
    if "\nEND" not in output or len(blocks) != len(passes):
        problems.append(f"the simulation ran {len(blocks)} of {len(passes)} passes")
    compared, cycles, aborted = 0, [], 0
    for index_of_pass, ((count, position, tokens, abort_at, expected), lines) in enumerate(zip(passes, blocks)):
        rows = {kind: [list(map(number, line.split()[1:])) for line in lines if line.startswith(kind + " ")] for kind in "LRDA"}
        where = f"pass {index_of_pass} (position {position}, tokens {tokens[:count]})"
        if rows["A"] and not abort_at:
            problems.append(f"{where}: never finished")
        seen = [0] * len(expected)
        for slot, index, value in rows["L"]:
            if slot is None or slot >= len(expected) or index != seen[slot]:
                problems.append(f"{where}: unexpected logit {index} of token {slot}")
                break
            if value != expected[slot][index]:
                problems.append(f"{where}: logit {index} of token {slot} is {value}, not {expected[slot][index]}")
                break
            seen[slot] += 1
        compared += sum(seen)
        want = [[int(np.argmax(row)), int(row.max())] for row in expected]
        if rows["A"]:
            aborted += 1
            if rows["R"] != want[:len(rows["R"])]:
                problems.append(f"{where}: wrong results in an aborted pass")
            continue
        if rows["R"] != want:
            problems.append(f"{where}: results {rows['R']}, not {want}")
        if any(n != vocab for n in seen):
            problems.append(f"{where}: {seen} logits")
        cycles.append(rows["D"][0][0] if rows["D"] else 0)
    return problems, compared, cycles, aborted


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=tuple(BOARD_CONTEXT), default="260k")
    parser.add_argument("--vocab-keep", type=Path)
    parser.add_argument("--rtl", type=Path, default=ROOT / "rtl/decode2")
    parser.add_argument("--flash", choices=("ideal", "ddr"), default="ideal")
    parser.add_argument("--room", type=int, default=4, help="TOKENS of the design")
    parser.add_argument("--tokens", type=int, default=4, help="most tokens per pass")
    parser.add_argument("--plan", choices=("full", "reject", "mixed", "fuzz"), default="full")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--context", type=int, help="MAX_SEQ of the design, to reach the end of the context sooner (260K only)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--tiny", type=int, metavar="SEED", help="use a small model cut out of the 260K one")
    parser.add_argument("--kv-bits", type=int, choices=(4, 8), default=4)
    parser.add_argument("--passes", type=int, default=40, help="for --plan fuzz")
    parser.add_argument("--stall", type=int, default=0, help="percentage of cycles in which the ideal stream has no byte")
    parser.add_argument("--old-units", action="store_true", help="FAST_UNITS=0")
    parser.add_argument("--fault", type=int, default=0)
    parser.add_argument("--check", action="store_true", help="with the checks built into the RTL (DECODE_CHECK)")
    parser.add_argument("--name", default="icarus")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    context = args.context or (20 if args.tiny else BOARD_CONTEXT[args.model])
    steps = args.steps or context
    export = tiny_export(args.tiny) if args.tiny else load_export(args.model, args.vocab_keep)
    image, parameters = rtl_parameters(export, args.model, args.kv_bits)
    parameters |= {"TOKENS": args.room, "MAX_SEQ": context, "FAST_UNITS": int(not args.old_units)}
    prompt = [1, 5, 9] if args.tiny else PROMPT[args.model]
    longest = 40_000 * args.tokens if args.tiny else 300_000             # about where a random abort or second start should fall
    if args.vocab_keep:
        kept_ids = json.loads(args.vocab_keep.read_text(encoding="utf-8"))["kept_original_ids"]
        prompt = [kept_ids.index(token) for token in prompt]
    work = ROOT / "build" / "icarus" / args.name
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    (work / "model.utpu").write_bytes(bundle_bytes(export, args.kv_bits, context if args.tiny else BOARD_CONTEXT[args.model]))
    (work / "flash.mem").write_text("\n".join(map("{:02x}".format, image)) + "\n", encoding="ascii")
    with Engine(work / "model.utpu") as engine:
        if args.plan == "fuzz":
            passes, kept, rejected = fuzz(engine, args.passes, args.room, context, longest, random.Random(args.seed))
        else:
            passes, kept, rejected = schedule(engine, prompt, steps, args.tokens, args.room, context, args.plan, longest, random.Random(args.seed))
        vocab = engine.vocab
    rng = random.Random(args.seed)
    wild = args.plan in ("mixed", "fuzz")
    pokes = [rng.choice([1, 2, rng.randint(3, longest // 2)]) if wild and expected and rng.random() < 0.5 else 0 for *_, expected in passes]
    gaps = [rng.choice([0, 0, 1, 2, rng.randint(3, 40)]) if wild else 0 for _ in passes]
    (work / "plan.txt").write_text("".join(f"{c} {p} {sum(t << 16 * i for i, t in enumerate(tokens)):016x} {a} {poke} {gap}\n"
                                          for (c, p, tokens, a, _), poke, gap in zip(passes, pokes, gaps)), encoding="ascii")
    values = {"image": (work / "flash.mem").relative_to(ROOT).as_posix(), "size": len(image), "stall": args.stall}
    (work / "bench.sv").write_text(BENCH % {
        "pos": max(context - 1, 1).bit_length() - 1, "tokens": 16 * args.room - 1, "parameters": ", ".join(f".{k}({v})" for k, v in parameters.items()),
        "plan": (work / "plan.txt").relative_to(ROOT).as_posix(), "stream": (DDR if args.flash == "ddr" else IDEAL) % values}, encoding="utf-8")
    rtl = args.rtl.resolve()
    sources = [rtl / name for name in (SOURCES[0], *EXTRA, *SOURCES[1:])]
    if args.flash == "ddr":
        sources += [rtl / READER[0], *READER[1:]]
    subprocess.run(["iverilog", "-g2012", "-s", "bench", "-o", str(work / "bench.vvp"), *(["-DDECODE_CHECK"] if args.check else []),
                    str(work / "bench.sv"), *map(str, sources)], cwd=ROOT, check=True, stderr=(work / "build.log").open("w"))
    began = time.time()
    with (work / "run.log").open("w") as log:
        code = subprocess.run(["vvp", "-n", str(work / "bench.vvp"), *([f"+fault={args.fault}"] if args.fault else [])], cwd=ROOT, stdout=log, stderr=log).returncode
    problems, compared, cycles, aborted = compare(passes, "\n" + (work / "run.log").read_text(), vocab)
    if code:
        problems.append(f"vvp stopped with status {code}")
    result = {"status": "fail" if problems else "pass", "simulator": "Icarus Verilog", "model": f"tiny {args.tiny}" if args.tiny else args.model, "kv_bits": args.kv_bits, "flash": args.flash, "context": context, "room": args.room,
              "tokens_per_pass": args.tokens, "plan": args.plan, "seed": args.seed, "steps": kept, "passes": len(cycles), "logits_compared": compared,
              "overwritten_tokens" if args.plan == "fuzz" else "rejected_tokens": rejected, "aborted_passes": aborted, "second_starts": sum(p > 0 for p in pokes),
              "refused_requests": sum(not p[4] for p in passes), "problems": len(problems), "first_problem": problems[0] if problems else None,
              "cycles": cycles, "seconds": round(time.time() - began, 1)}
    print(json.dumps(result))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return int(bool(problems))


if __name__ == "__main__":
    sys.exit(main())
