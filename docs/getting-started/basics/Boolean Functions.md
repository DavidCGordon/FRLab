# Boolean Functions

A feedback register is a row of bits and a rule that computes the next row
from the current one. The rule is a list of Boolean functions, one for each
bit. This page builds one such function twice, first as ordinary Python and
then with FRLab, and shows what the library's version can do that the plain
function cannot.

## A function in plain Python

A Boolean function takes bits and returns a bit. On the integers 0 and 1,
Python's `&` is AND and `^` is XOR (exclusive or, which is addition modulo 2),
so this is the function $`g(s) = s_0 s_1 \oplus s_2`$:

```python
def g_by_hand(s):
    return (s[0] & s[1]) ^ s[2]
```

`s` is a list of bits and `s[i]` is bit `i`. To try every input, count from
0 to 7 and split each number into bits. Bit `i` of the integer `n` is
`(n >> i) & 1`, so bit 0 is the last binary digit:

```python
def bits(n, size):
    return [(n >> i) & 1 for i in range(size)]

print(bits(6, 3))
# [0, 1, 1]
```

6 is 110 in binary, read from the right: bit 0 is 0, bits 1 and 2 are 1. FRLab
reads an integer as a register state the same way.

Evaluating `g_by_hand` on every input gives its truth table. Entry `n` is the
value on the bits of `n`:

```python
print([g_by_hand(bits(n, 3)) for n in range(8)])
# [0, 0, 0, 1, 1, 1, 1, 0]
```

Entry 3 is 1 because 3 is `[1, 1, 0]`, where $`s_0 s_1 = 1`$ and $`s_2 = 0`$.
Entry 7 is 0 because both terms are 1 and $`1 \oplus 1 = 0`$.

## The same function in FRLab

FRLab builds a function out of nodes. `VAR(i)` reads input bit `i`, and the
gates `XOR`, `AND`, `OR`, `NOT`, `XNOR`, `NAND` and `NOR` combine other nodes.
`NOT` takes one argument and the other gates take any number.

```python
from FRLab.BooleanLogic import AND, NOT, OR, VAR, XOR

g = XOR(AND(VAR(0), VAR(1)), VAR(2))

print([g.eval(bits(n, 3)) for n in range(8)])
# [0, 0, 0, 1, 1, 1, 1, 0]
```

`g` has the same truth table as `g_by_hand`. The difference is that `g` is a
data structure, a graph of nodes, so the library can read it as well as run
it:

```python
print(g)
# XOR(AND(VAR(0),VAR(1)),VAR(2))
print(g.anf_str(), g.degree())
# 2,(0,1) 2
```

Every Boolean function can be written in exactly one way as an XOR of
distinct products of distinct inputs, where the constant 1 counts as the
product of no inputs: its *algebraic normal form* (ANF).
[Algebraic Normal Form](../../theory/boolean-functions/Algebraic%20Normal%20Form.md)
proves the uniqueness and shows how to compute the form from a truth table.

`anf_str` lists the products, separated by commas: `2` is $`s_2`$ on its own
and `(0,1)` is the product $`s_0 s_1`$. The *degree* is the number of inputs in
the largest product, here 2. The degree bounds how many different products an
attack must deal with, as
[Equations from a Register](../cryptanalysis/Equations%20from%20a%20Register.md#why-the-register-matters)
shows.

A gate's ANF is not always its formula. OR has three terms, because
$`s_0 \lor s_1 = s_0 \oplus s_1 \oplus s_0 s_1`$:

```python
print(OR(VAR(0), VAR(1)).anf_str())
# 0,1,(0,1)
```

## Generating code

`generate_python` writes the function out as Python statements. Each call
returns a list of lines:

```python
print("\n".join(g.generate_python()))
# output = ((array[0] & array[1]) ^ array[2])
```

This is `g_by_hand` with `array` in place of `s`. FRLab runs registers fast by
compiling code like this, as [Compiling the Update](Compiling%20the%20Update.md)
shows. The same graph also produces C, VHDL and LaTeX: see the methods of
[`BooleanFunction`](../../../src/FRLab/BooleanLogic/BooleanFunction.py) in the
API reference.

## Shared nodes

A node can be used more than once. Here `t` appears twice in `h`:

```python
t = AND(VAR(0), VAR(1))
h = XOR(t, NOT(t), VAR(2))

print("\n".join(h.generate_python()))
# fn_1 = (array[0] & array[1])
# output = (fn_1 ^ (1-(fn_1)) ^ array[2])
print(h.anf_str())
# True,2
```

The generated code computes `t` once, as `fn_1`, and uses the result twice.
`1-(x)` is NOT on the values 0 and 1. The ANF shows that the two uses cancel:
$`t \oplus (1 \oplus t) \oplus s_2 = 1 \oplus s_2`$, and `anf_str` writes the
constant term 1 as `True`.

Next: [A Register by Hand](A%20Register%20by%20Hand.md) uses `g` as the
feedback of a 4-bit register.
