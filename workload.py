"""Deterministic synthetic reading and early-fact recall prompts."""

from dataclasses import dataclass
from random import Random


ANSWERS = (
    "cobalt lantern", "silver compass", "amber telescope", "violet anchor",
    "crimson kettle", "golden violin", "copper feather", "scarlet ribbon",
)
PLACES = ("east hall", "west stairwell", "loading dock", "reading room", "roof terrace")
ACTIONS = (
    "a caretaker checked the window latches",
    "the volunteers counted the folding chairs",
    "a clerk placed a stack of forms on the counter",
    "the maintenance team replaced a worn floor mat",
    "two visitors returned their badges at the front desk",
    "the lighting timer was adjusted before closing",
    "the supervisor signed the daily inspection sheet",
)


@dataclass(frozen=True)
class Workload:
    input_ids: list[int]
    fact_start_token: int
    fact_end_token: int
    answer: str


def build_workload(tokenizer, length, seed, case):
    rng = Random(seed + case)
    # An odd stride cycles through all eight answers before repeating.
    answer = ANSWERS[(seed + 3 * case) % len(ANSWERS)]
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    intro = encode(
        "<|im_start|>user\nRead the archive notes and answer the question at the end. "
        "The first entry records a detail that may be needed later.\n\n"
        "Archive opening record\nNight-shift archive passphrase (two words):"
    )
    fact = encode(f" {answer}\n\n")
    suffix = encode(
        "\n\nWhat is the complete two-word night-shift archive passphrase in the opening record? "
        "Copy the two words exactly, in order.\n<|im_end|>\n<|im_start|>assistant\n"
    )
    filler_length = length - len(intro) - len(fact) - len(suffix)
    if filler_length < 1:
        raise ValueError("Prompt length is too small for the workload")
    filler = []
    index = 0
    while len(filler) < filler_length:
        index += 1
        filler.extend(encode(
            f"Entry {index}: In the {rng.choice(PLACES)}, {rng.choice(ACTIONS)}. "
            f"The log was filed at {rng.randrange(8, 19):02d}:{rng.randrange(60):02d}.\n"
        ))
    return Workload(intro + fact + filler[:filler_length] + suffix,
                    len(intro), len(intro) + len(fact), answer)


POSITIONS = ("outside", "inside", "recent")
REPLICATION_POSITIONS = ("far_outside", *POSITIONS)
FRESH_FIRST_WORDS = ("bronze", "jade", "coral", "navy", "teal", "marble")
FRESH_LAST_WORDS = ("button", "mirror", "beacon", "pencil", "basket", "drum")


def replication_case(case, seed):
    """Twelve phrases, each crossed with two of four shared filler streams."""
    phrase, replicate = divmod(case, 2)
    first_word, variant = divmod(phrase, 2)
    answer = f"{FRESH_FIRST_WORDS[first_word]} {FRESH_LAST_WORDS[(first_word + variant) % 6]}"
    filler = (phrase + 2 * replicate) % 4
    return answer, filler, seed + 10_000 + 1009 * filler


ADJECTIVES = ("amber", "cobalt", "copper", "golden", "ivory", "silver", "violet", "wooden")
OBJECTS = ("anchor", "compass", "feather", "kettle", "lantern", "ribbon", "telescope", "violin")


def build_position_workloads(tokenizer, length, window, decode_inputs, seed, case, *, replication=False):
    """Move a single record among intact filler entries in the same token stream."""
    answers = [f"{adjective} {object_}" for adjective in ADJECTIVES for object_ in OBJECTS]
    Random(seed).shuffle(answers)
    answer = answers[case]
    filler_seed = seed + 1009 * (case + 1)
    if replication:
        answer, _, filler_seed = replication_case(case, seed)
    rng = Random(filler_seed)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    intro = encode(
        "<|im_start|>user\nRead the records below and answer the question at the end. "
        "A single archive access record gives the two-word night-shift passphrase.\n\n"
    )
    suffix = encode(
        "\n\nWhat is the complete two-word night-shift archive passphrase? "
        "Copy the two words exactly, in order.\n<|im_end|>\n<|im_start|>assistant\n"
    )
    label = encode("Archive access record\nNight-shift passphrase (two words):")
    fact = encode(f" {answer}")
    record = label + fact + encode("\n\n")
    filler_length = length - len(intro) - len(record) - len(suffix)
    filler, boundaries = [], []
    while len(filler) < filler_length:
        index = len(boundaries) + 1
        boundaries.append(len(filler))
        place, action = rng.choice(PLACES), rng.choice(ACTIONS)
        hour, minute = rng.randrange(8, 19), rng.randrange(60)
        text = rng.choice((
            f"Entry {index}: In the {place}, {action}. Filed at {hour:02d}:{minute:02d}.\n",
            f"Shift note {index}, {hour:02d}:{minute:02d}. Location: {place}. During the shift, {action}.\n",
            f"{hour:02d}:{minute:02d} | Observation {index} | At the {place}, {action}.\n",
        ))
        filler.extend(encode(text))
    filler = filler[:filler_length]

    boundary = length - window
    first_safe = boundary + decode_inputs - len(intro)
    outside = [offset for offset in boundaries
               if len(intro) + offset + len(record) <= boundary]
    inside = [offset for offset in boundaries if offset >= first_safe]
    recent = [offset for offset in inside if offset <= filler_length - 32]
    if not outside or not inside or not recent or recent[-1] <= inside[0]:
        raise ValueError("Prompt too short to place the record in three distinct positions")
    locations = (outside[-1], inside[0], recent[-1])
    workloads = {}
    positions = POSITIONS
    if replication:
        far = [offset for offset in outside if len(intro) + offset + len(record) <= boundary // 2]
        if not far or far[-1] >= outside[-1]:
            raise ValueError("Prompt too short for a distinct far-outside placement")
        positions = REPLICATION_POSITIONS
        locations = (far[-1], *locations)
    for name, offset in zip(positions, locations, strict=True):
        fact_start = len(intro) + offset + len(label)
        workloads[name] = Workload(
            intro + filler[:offset] + record + filler[offset:] + suffix,
            fact_start, fact_start + len(fact), answer,
        )
    return workloads
