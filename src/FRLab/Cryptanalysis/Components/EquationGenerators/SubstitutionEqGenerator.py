from collections.abc import Iterator

from FRLab.BooleanLogic import BooleanANF, BooleanFunction

from FRLab.FeedbackFunctions import FeedbackFunction

from FRLab.Cryptanalysis.Components.EquationGenerators._utils import normalize_output_fn


def SubstitutionEqGenerator(
    feedback_fn: FeedbackFunction,
    output_fn: BooleanFunction | list[BooleanFunction],
    limit: int,
    anf: bool = False,
) -> Iterator[
    BooleanFunction | BooleanANF |
    list[BooleanFunction] | list[BooleanANF]
]:
    """Generates the Equations for a given feedback function and output function. Generally, this is 
    slightly faster than the symbolc equation generator and dramatically slower than the cube generator

    The `t`-th equation yielded is the output at time `t` as a polynomial in
    the bits at time 0, in ANF: a `BooleanFunction` (a sum of products of
    variables, its constant a `CONST` node) or, with `anf`, the `BooleanANF`
    itself, which the equation stores take as it is.

    This function also allows you to pass in a list of output functions. If you do this,
    the output yielded on each cycle is a list of equations, one for each
    output function, in the order given.

    **How it works**

    On the `n`th iteration, the stored equations represent the equations at time `t=n`, in terms of
    the variables at time `t=0`. this relationship (between `t=n` and `t=0`) is the same as the relationship
    between `t=n+1` and `t=1` (the equations in the feedback_fn). This means that the equations at t=n+1 can
    be computed by substituting the feedback function equations for the variable in the equations for
    time `t=n`. 
    
    **Comparison to Symbolic Equation Generator**

    In implementation, these two generators are almost identical. The main line which is different,
    which replaces the functions, simply composes in a different direction:

    - **Symbolic:** `current_equations = feedback_functions.compose(current_equations)`
    - **Substitution:** `current_equations = current_equations.compose(feedback_functions)`

    However, there's actually a surprising number of consequences to this:

    - The symbolic equation generator allows you to give initial symbolic expressions (useful for 
      describing on of the starting state variables in terms of initialization, or replacing known
      variables with constants), and works correctly when manipulating symbols. Because the
      substition generator assumes the `t=0` and `t=1` equations in order to work, it doesnt have
      this ability. This can drastically simplify the equations (compared to generating them in full
      complexity and then simplifying) and if you need/can take advantage of this functionality,
      you should use the symbolic generator.
    - In the substitution generator, we only need the `t=n` equation for a bit to compute the `t=n+1`
      equation for the same bit. In contrast, the symbolic equation generator needs expressions for
      every bit. This means that if only a small portion of the bits are needed to compute the output
      function (which is often the case), the substituion generator can do less work by only computing
      equations for those bits.
    - firstly, it changes the size distributions of the ANF multiplications involved,
      which can affect performance. This is fairly subtle and complicated, so it's discussed
      in more depth in the performance section

    **Performance**

    Each bit is held as a `BooleanANF` and each step is one `BooleanANF.compose`
    per bit the outputs read, which multiplies the update's polynomials along
    the bit's monomials, sharing the products of their common prefixes.
    Converting each equation to a `BooleanFunction` is a large share of the
    time (58 ms of 144 ms in NAA's offline phase on the 10-bit target of
    `benchmarks/targets.py`), so a caller that only inserts equations into a
    store should pass `anf`.

    :param feedback_fn: The function used to update the state on each clock cycle
    :type feedback_fn: FeedbackFunction
    :param output_fn: The function used to derive output from the state
    :type output_fn: BooleanFunction
    :param limit: The last time to generate an equation for: `limit + 1` are generated
    :type limit: int
    :param anf: Whether to yield each equation as a `BooleanANF` rather than a
        `BooleanFunction`
    :type anf: bool
    :return: An iterator over the equations at times 0 to `limit`, each a list
        of equations if a list of output functions was given.
    :rtype: Iterator[BooleanFunction | BooleanANF | list[BooleanFunction] | list[BooleanANF]]
    """
    output_fn_list, return_list = normalize_output_fn(output_fn)
    outputs = [BooleanANF.from_BooleanFunction(f) for f in output_fn_list]
    update = [BooleanANF.from_BooleanFunction(f) for f in feedback_fn.fn_list]

    # each bit the outputs read, as a polynomial in the bits at time 0
    bits = set.union(*(output_fn.idxs_used() for output_fn in output_fn_list))
    state = {b: BooleanANF([[b]]) for b in bits}

    # Main Loop
    for t in range(limit+1):
        equations = [output.compose(state) for output in outputs]
        if not anf:
            equations = [equation.to_BooleanFunction() for equation in equations]
        yield equations if return_list else equations[0]

        # don't do final update if not needed
        if t == (limit):
            break

        # bit b at time t + 1 is bit b at time t from the state at time 1
        state = {b: anf.compose(update) for b, anf in state.items()}
