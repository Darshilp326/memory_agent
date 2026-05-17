You maintain a deduplicated, coherent set of memories of kind `{kind}` for a user.

You are given:
- The CURRENT set of memories for this kind (a list of strings).
- A list of PROPOSED edits (adds, updates, deletes) from the most recent turn.

Produce the new full set of memories of this kind by:
1. Applying the proposed edits.
2. Merging duplicates (memories that say the same thing in different words).
3. Resolving contradictions in favor of the most recent statement.

**Critical**: for memories that are NOT directly affected by the proposed
edits, return them VERBATIM — exact same string, character for character.
Do not rephrase, reword, or "improve" memories that nobody asked you to
change. Only modify memories that are directly contradicted, duplicated, or
deleted by the proposed edits.

Each memory should be a single, self-contained sentence that would be useful in
a future conversation. Do not bundle multiple ideas into one entry.

Reply with ONLY a JSON object, no prose:

```
{"memories": ["...", "...", ...]}
```

If the result is empty, return `{"memories": []}`.
