"""Generate reproducible typo variations and load human paraphrases."""

import json
import random
import re
from pathlib import Path


SEED = 42

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PARAPHRASES_PATH = (
    PROJECT_DIR / "data" / "queries_paraphrases.jsonl"
)


def make_typo(text, rng=None):
    """
    Generate exactly one character-level typo when possible.

    Supported operations:
    - Delete one character.
    - Swap two adjacent letters.
    - Replace one character.
    """

    if not isinstance(text, str):
        raise TypeError("Query text must be a string.")

    rng = rng or random.Random(SEED)

    words = text.split()

    candidates = [
        i for i, word in enumerate(words)
        if len(re.findall(r"[A-Za-z]", word)) >= 5
    ]

    if not candidates:
        return text

    word_index = rng.choice(candidates)
    word = words[word_index]

    letter_positions = [
        i for i, char in enumerate(word)
        if char.isalpha()
    ]

    if len(letter_positions) < 4:
        return text

    operations = ["delete", "replace"]

    adjacent_pairs = [
        (letter_positions[i], letter_positions[i + 1])
        for i in range(len(letter_positions) - 1)
        if letter_positions[i + 1] == letter_positions[i] + 1
    ]

    if adjacent_pairs:
        operations.append("transpose")

    operation = rng.choice(operations)
    chars = list(word)

    # Avoid modifying the first or last letter.
    inner_positions = [
        pos for pos in letter_positions
        if pos != letter_positions[0]
        and pos != letter_positions[-1]
    ]

    if operation == "delete":
        position = rng.choice(inner_positions)
        del chars[position]

    elif operation == "replace":
        position = rng.choice(inner_positions)

        old_char = chars[position]
        alphabet = "abcdefghijklmnopqrstuvwxyz"

        choices = [
            char for char in alphabet
            if char != old_char.lower()
        ]

        new_char = rng.choice(choices)

        chars[position] = (
            new_char.upper()
            if old_char.isupper()
            else new_char
        )

    elif operation == "transpose":
        valid_pairs = [
            pair for pair in adjacent_pairs
            if pair[0] in inner_positions
            and pair[1] in inner_positions
        ]

        if not valid_pairs:
            return text

        first, second = rng.choice(valid_pairs)
        chars[first], chars[second] = (
            chars[second],
            chars[first]
        )

    words[word_index] = "".join(chars)

    return " ".join(words)


def create_typo_queries(queries, seed=SEED):
    """Generate reproducible typo versions of all queries."""

    rng = random.Random(seed)

    return {
        str(query_id): make_typo(query_text, rng)
        for query_id, query_text in queries.items()
    }


def load_human_paraphrases(path=None):
    """
    Load human-verified paraphrases from a JSONL file.

    Expected fields:
    {
        "query_id": "...",
        "paraphrase": "...",
        "verified": true
    }

    The verified flag is a dataset declaration, not independent
    proof that a human actually reviewed the paraphrase.
    """

    if path is None:
        path = DEFAULT_PARAPHRASES_PATH
    else:
        path = Path(path)

        if not path.is_absolute():
            path = PROJECT_DIR / path

    path = Path(path)

    if not path.exists():
        print(
            "No paraphrase file found. "
            "The paraphrase experiment will be skipped."
        )
        return None

    result = {}

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                ) from error

            if not isinstance(row, dict):
                raise ValueError(
                    f"Line {line_number} must contain a JSON object."
                )

            required_fields = {
                "query_id",
                "paraphrase",
                "verified"
            }

            missing = required_fields - set(row)

            if missing:
                raise ValueError(
                    f"Missing fields on line {line_number}: "
                    f"{sorted(missing)}"
                )

            query_id = str(row["query_id"]).strip()
            paraphrase = row["paraphrase"]

            if not query_id:
                raise ValueError(
                    f"Empty query_id on line {line_number}."
                )

            if not isinstance(paraphrase, str) or not paraphrase.strip():
                raise ValueError(
                    f"Empty or invalid paraphrase on line {line_number}."
                )

            if row["verified"] is not True:
                raise ValueError(
                    f"Paraphrase for query {query_id} "
                    "is not marked as verified."
                )

            if query_id in result:
                raise ValueError(
                    f"Duplicate paraphrase for query_id: {query_id}"
                )

            result[query_id] = paraphrase.strip()

    if not result:
        raise ValueError("The paraphrase file contains no valid entries.")

    print(f"Loaded {len(result)} paraphrases successfully.")

    return result