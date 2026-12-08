# wer.py
# Computing word error rate (WER) with separate substitution, deletion and insertion counts.
# This lives in its own file with no audio imports so evaluate.py can use it without loading pydub/ffmpeg.

import math


def word_error_rate(
    reference: str, hypothesis: str
) -> tuple[float, int, int, int]:
    """
    Computes the word error rate (WER) between a reference and a hypothesis using word-level edit distance.
    The counts are returned separately so callers can add them up across many segments before computing a corpus-level WER.

    :param reference: the correct text, as space-separated words
    :param hypothesis: the predicted text, as space-separated words
    :return: a tuple of (WER, substitutions, deletions, insertions)
    """
    reference_words = reference.split()
    hypothesis_words = hypothesis.split()

    # Building the edit-distance table, plus three tables that track how many of each error type the best path through it uses.
    rows = len(reference_words) + 1
    columns = len(hypothesis_words) + 1
    distances = [[0] * columns for _ in range(rows)]
    substitutions = [[0] * columns for _ in range(rows)]
    deletions = [[0] * columns for _ in range(rows)]
    insertions = [[0] * columns for _ in range(rows)]

    # Filling the first column and row: matching words against an empty string costs one deletion or insertion per word.
    for row in range(1, rows):
        distances[row][0] = row
        deletions[row][0] = row

    for column in range(1, columns):
        distances[0][column] = column
        insertions[0][column] = column

    for row, reference_word in enumerate(reference_words, start=1):
        for column, hypothesis_word in enumerate(hypothesis_words, start=1):
            # Carrying the diagonal value over unchanged when the words match, since a match costs nothing.
            if reference_word == hypothesis_word:
                distances[row][column] = distances[row - 1][column - 1]
                substitutions[row][column] = substitutions[row - 1][column - 1]
                deletions[row][column] = deletions[row - 1][column - 1]
                insertions[row][column] = insertions[row - 1][column - 1]
                continue

            # Comparing a substitution (diagonal), a deletion (from above) and an insertion (from the left).
            # Each option is a tuple led by its total distance, so min() picks the cheapest and ties fall back to the error counts.
            choices = (
                (
                    distances[row - 1][column - 1] + 1,
                    substitutions[row - 1][column - 1] + 1,
                    deletions[row - 1][column - 1],
                    insertions[row - 1][column - 1],
                ),
                (
                    distances[row - 1][column] + 1,
                    substitutions[row - 1][column],
                    deletions[row - 1][column] + 1,
                    insertions[row - 1][column],
                ),
                (
                    distances[row][column - 1] + 1,
                    substitutions[row][column - 1],
                    deletions[row][column - 1],
                    insertions[row][column - 1] + 1,
                ),
            )
            distances[row][column], substitutions[row][column], deletions[row][
                column
            ], insertions[row][column] = min(choices)

    # Handling an empty reference separately, since dividing by zero words is undefined: any output counts as infinite WER.
    reference_length = len(reference_words)
    if reference_length == 0:
        if not hypothesis_words:
            return 0.0, 0, 0, 0
        return math.inf, 0, 0, len(hypothesis_words)

    return (
        distances[-1][-1] / reference_length,
        substitutions[-1][-1],
        deletions[-1][-1],
        insertions[-1][-1],
    )
