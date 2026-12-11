# Output and Saving

This page uses `chained`, the CMPR of [Chaining Registers](Chaining%20Registers.md).

## What FRLab prints

By default FRLab prints only warnings and errors. One setting chooses how much
it prints, using the levels of Python's `logging` module:

```python
import logging

import FRLab

FRLab.logging.level = logging.INFO
chained.estimate_LC(0)
```

At `INFO`, each stage of the work prints a line when it starts and a line with
its running time when it finishes, and the stages inside it are indented
beneath it:

```text
Linear complexity estimate
|   Root expressions
|   Root expressions finished: 0.00 s
|
|   Evaluating bounds
|   |   Bit 0: linear complexity between 16.374 and 18
|   Evaluating bounds finished: 0.00 s
Linear complexity estimate finished: 0.07 s
```

`logging.DEBUG` adds the detail inside each stage, such as the steps of a
solver. `"OFF"` prints nothing at all, not even warnings, and
`logging.WARNING` restores the default:

```python
FRLab.logging.level = logging.WARNING
```

Output goes to standard output. Long computations show progress bars in a
terminal; when the output is redirected to a file, they write a plain progress
line every ten seconds instead, so `python run.py > run.log` keeps a usable
record. `FRLab.logging` is a name inside FRLab, not Python's `logging` module,
which is still imported as usual.

## Saving and loading

Registers, feedback functions and Boolean functions save to JSON files and load
back:

```python
chained.to_file("chained.json")
same = CMPR.from_file("chained.json")
print(same.blocks)
# [[3, 4, 5, 6, 7], [0, 1, 2]]
```

A saved register keeps both its current state and its seed:

```python
reg = FeedbackRegister(1, chained)
reg.clock(compiled=False)
reg.to_file("register.json")
loaded = FeedbackRegister.from_file("register.json")
print(loaded)
# 00000010
loaded.reset()
print(loaded)
# 00000001
```

Objects can share parts: two registers can use the same feedback function.
Saving them one at a time stores the function twice, and loading gives two
separate copies. [`generate_JSON`](../../../src/FRLab/JSON_Serialization.py)
stores several objects in one document and keeps what they share shared, and
`parse_JSON` loads them back:

```python
from FRLab.JSON_Serialization import generate_JSON, parse_JSON

a, b = FeedbackRegister(1, chained), FeedbackRegister(2, chained)
a2, b2 = parse_JSON(generate_JSON(a, b))
print(a2.fn is b2.fn)
# True
```

`generate_JSON` returns a dictionary, which `json.dump` writes to a file.

That completes the basics. [Getting Started](../index.md) lists the
cryptanalysis series, which builds on these pages, and the
[API reference](../../../src/FRLab) documents every class.
