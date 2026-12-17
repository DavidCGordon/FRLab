import math
from itertools import product

import numpy as np
import sympy
from galois import egcd

from FRLab.FeedbackFunctions import MPR
from FRLab.FeedbackRegister import FeedbackRegister

from FRLab.Tools.RegisterSynthesis.lfsrSynthesis import berlekamp_massey


def modular_compose(remainders: list[int], moduli: list[int]) -> tuple[int, int]:
    """Solve x = r_i modulo m_i for every i at once: the Chinese remainder theorem.

    The moduli need not be coprime: two congruences are compatible when their
    remainders agree modulo the gcd of their moduli, and then they combine
    into one modulo the lcm.

    :param remainders: The remainders r_i.
    :type remainders: list[int]
    :param moduli: The moduli m_i, one for each remainder.
    :type moduli: list[int]
    :return: The least nonnegative solution x, and the modulus (the lcm of the
        m_i) it is unique modulo.
    :rtype: tuple[int, int]
    :raises ValueError: If the lists differ in length or are empty, or two
        congruences contradict each other.
    """
    if (len(remainders) != len(moduli)):
        raise ValueError("Every remainder needs a modulus and every modulus a remainder")
    if len(remainders) == 0:
        raise ValueError("There is no system to solve")

    curr_remainder = remainders[0]
    curr_modulus = moduli[0]

    #Merge the solution with remaining equations
    for i in range(1,len(remainders)):
        merge_rem = remainders[i]
        merge_mod = moduli[i]

        common_factor = math.gcd(curr_modulus, merge_mod)
        if (curr_remainder % common_factor != merge_rem % common_factor):
            raise ValueError # No solution exists

        # Merge the two equations
        _, bezout_current, bezout_merge = egcd(
            curr_modulus // common_factor,
            merge_mod //  common_factor
        )

        # Potential overflow here:
        new_mod = curr_modulus // common_factor * merge_mod; # LCM of m1 and m2
        curr_remainder = (
            merge_rem * (bezout_current) * (curr_modulus//common_factor) +
            curr_remainder * (bezout_merge) * (merge_mod//common_factor)
        ) % new_mod
        curr_modulus = new_mod

    return curr_remainder, curr_modulus

def bezout(numbers: list[int]) -> tuple[int, list[int]]:
    """The gcd of several integers, with coefficients that write it as their combination.

    :param numbers: The integers a_1, ..., a_k, at least one.
    :type numbers: list[int]
    :return: Their gcd g, and coefficients c_i with c_1 a_1 + ... + c_k a_k = g.
    :rtype: tuple[int, list[int]]
    :raises ValueError: If `numbers` is empty.
    """
    if not numbers:
        raise ValueError("The gcd of no numbers is not defined")
    if len(numbers) == 1:
        return (numbers[0], [1])

    # Start with the first two numbers
    a = numbers[0]
    b = numbers[1]
    g, x, y = egcd(a, b)
    coefficients = [x, y]

    # Iteratively incorporate the rest of the numbers
    for i in range(2, len(numbers)):
        c = numbers[i]
        # Calculate g' = gcd(g, c) and coefficients s, t such that g*s + c*t = g'
        g_prime, s, t = egcd(g, c)

        # Update coefficients for all previous numbers:
        for j in range(len(coefficients)):
            coefficients[j] *= s
        coefficients.append(t)
        g = g_prime

    return (g, coefficients)

def order(num: int, mod: int, multiple: int | None = None) -> int:
    """The multiplicative order of `num` modulo `mod`: the least k >= 1 with num^k = 1.

    The exponents e with num^e = 1 are exactly the multiples of the order k:
    writing e = qk + r with 0 <= r < k gives num^r = 1, and r = 0 because k is
    the least positive such exponent. So the order is reached from any one
    such exponent e = kc by removing the cofactor c, one prime at a time. For
    a prime p dividing e,

        num^(e/p) = 1   exactly when   k divides e/p   exactly when   p divides c,

    so p is divided out of e for as long as the power stays 1. When no prime
    of e can be divided out, c has no prime factor, so c = 1 and e = k.

    The starting exponent is Carmichael's lambda(mod), the exponent of the
    group of units modulo `mod`, unless the caller knows another. The work is
    then two factorizations (`mod`, for lambda, and the exponent) and at most
    log2(e) modular powers, where counting up through the powers of `num`
    takes k multiplications.

    :param num: The element; it must be coprime to `mod`.
    :type num: int
    :param mod: The modulus, at least 1.
    :type mod: int
    :param multiple: An exponent known to send `num` to 1, to start from in
        place of lambda(mod). Passing it avoids factoring `mod`, and `mod - 1`
        when `mod` is prime: 2 has order 521 modulo 2^521 - 1, and
        `multiple=521` finds it where 2^521 - 2 cannot be factored.
    :type multiple: int | None
    :return: The order of `num` in the group of units modulo `mod`.
    :rtype: int
    :raises ValueError: If `num` is not a unit modulo `mod` (no power of it is
        1), or `multiple` does not send it to 1.
    """
    if mod < 1:
        raise ValueError(f"The modulus must be at least 1, not {mod}")
    if mod == 1:
        # every integer is 0 = 1 modulo 1
        return 1
    num %= mod
    if math.gcd(num, mod) != 1:
        raise ValueError(
            f"{num} has no multiplicative order modulo {mod}: they share the factor "
            f"{math.gcd(num, mod)}, which every power of {num} keeps"
        )

    if multiple is None:
        multiple = carmichael_lambda(mod)
    elif multiple < 1 or pow(num, multiple, mod) != 1:
        raise ValueError(f"{num}^{multiple} is not 1 modulo {mod}, so {multiple} is not a multiple of the order")

    exponent = multiple
    for prime in sympy.factorint(multiple):
        while exponent % prime == 0 and pow(num, exponent // prime, mod) == 1:
            exponent //= prime
    return exponent

def get_field(denominator: int) -> int:
    """The degree n of the least field GF(2^n) holding the elements of period `denominator`.

    An element of multiplicative order q lies in GF(2^n) exactly when q
    divides 2^n - 1, so n is the order of 2 modulo q (Roots and the Algebraic
    Closure, "Period and Field Membership").

    :param denominator: The period q, an odd positive integer.
    :type denominator: int
    :return: The order of 2 modulo q.
    :rtype: int
    :raises ValueError: If `denominator` is even, so that no power of 2 is 1
        modulo it.
    """
    # 2^n = 1 modulo q needs 2^n > q, so n is at least q's bit length. A period
    # that fills most of its field (q = 2^n - 1, or a large factor of it) has n
    # within a few times that length, and stepping through those degrees costs
    # less than `order`'s factorization of q - 1, which for a q such as
    # 2^521 - 1 is out of reach.
    if denominator > 1:
        power = 1
        for degree in range(1, 16 * denominator.bit_length() + 1):
            power = 2 * power % denominator
            if power == 1:
                return degree
    return order(2, denominator)

def euler_totient(x: int) -> int:
    """Euler's totient: how many of 1, ..., x are coprime to x (the units modulo x).

    :param x: A positive integer.
    :type x: int
    :return: phi(x), the product over the prime powers p^m of x of p^(m-1) (p - 1).
    :rtype: int
    """
    if x == 1:
        return 1

    output = 1
    for f,m in sympy.factorint(x).items():
        output *= (f**(m-1))*(f-1)
    return output

def carmichael_lambda(x: int) -> int:
    """Carmichael's function: the least exponent e with a^e = 1 for every unit a modulo x.

    For a prime power the units form a cyclic group, except modulo 2^m for
    m >= 3 where the largest order is 2^(m-2); so lambda is phi(p^m) for an
    odd prime or 2^m with m <= 2, and 2^(m-2) otherwise (Roots and the
    Algebraic Closure, "Properties of Roots"). For a general x it is the lcm
    over its prime powers.

    :param x: A positive integer.
    :type x: int
    :return: lambda(x).
    :rtype: int
    """
    if x == 1:
        return 1

    facts = []
    for f,m in sympy.factorint(x).items():
        if f**m in [2,4]:
            facts.append(f**m // 2)
        elif f == 2:
            facts.append(f**(m-2))
        else:
            facts.append((f**(m-1))*(f-1))

    # The units modulo x are the product of the units modulo each prime power
    # of x (the Chinese remainder theorem), so an exponent sends every unit to
    # 1 exactly when each factor's exponent divides it: the least is their lcm.
    return math.lcm(*facts)

def num_primitive_polynomials(degree: int) -> int:
    """How many primitive polynomials of a degree there are over GF(2).

    Each has `degree` roots, the primitive elements of GF(2^degree) in one
    Frobenius orbit, and there are phi(2^degree - 1) primitive elements.

    :param degree: The degree n.
    :type degree: int
    :return: phi(2^n - 1) / n.
    :rtype: int
    """
    return euler_totient(2**degree-1) // degree

def prime_modulus_primitivity_test(candidate: int, prime: int) -> bool:
    """Whether `candidate` generates the units modulo a prime p.

    Its order divides p - 1, and is p - 1 exactly when no proper divisor
    (p - 1) / q, for a prime q dividing p - 1, sends it to 1.

    :param candidate: An integer not divisible by p.
    :type candidate: int
    :param prime: The prime p.
    :type prime: int
    :return: True if the candidate has order p - 1.
    :rtype: bool
    """
    test_numbers = [prime // f for f in sympy.factorint(prime-1)]
    for n in test_numbers:
        if pow(candidate,n,prime) == 1:
            return False
    return True

def primitive_elements(prime: int, power: int, lim: int = 1000) -> list[int]:
    """Up to `lim` generators of the units modulo an odd prime power p^k.

    A generator modulo p lifts to generators modulo p^2, p^3, ..., by adding
    multiples of the lower power and keeping the sums whose order is
    lambda(p^(j+1)); the lifting is repeated up to p^k.

    :param prime: The odd prime p.
    :type prime: int
    :param power: The exponent k.
    :type power: int
    :param lim: How many generators to return at most.
    :type lim: int
    :return: Generators of the units modulo p^k, in no particular order.
    :rtype: list[int]
    """
    total_mod = prime**power

    base_set = set()
    for x in range(1,prime):
        if prime_modulus_primitivity_test(x,prime):
            base_set.add(x)

            if len(base_set) == lim:
                break

    current_set = set(base_set)
    for degree in range(1,power):
        if len(current_set) >= lim:
            break

        add = [n*(prime**degree) for n in range(1,prime)]
        curr_mod = prime**(degree+1)
        target_order = carmichael_lambda(curr_mod)

        current_set |= {
            (x+y)%total_mod for x,y in product(current_set,add)
            if order((x+y)%total_mod,curr_mod) == target_order
        }

    return list(current_set)[:lim]

# NEW STUFF (MOVE LATER)
def simple_precompute(n):
    output = []
    for factor,mult in sympy.factorint(n).items():
        output += [factor]*mult
    return sorted(output)

def simple_precompute2(n, field, multiples=100):
    n %= (2**field-1)
    conjugates = [(n*(2**i))%(2**field-1) for i in range(field)]

    #for p in [3,5,7,11,13,17,19,23,29][:nprimes]:
    targets = []
    for i in range(multiples):
        targets += [c + i*(2**field-1) for c in conjugates]

    targets = sorted(targets)
    best = simple_precompute(targets[0])
    best_score = sum(best)*len(best)
    for new_target in targets[1:]:
        if 2*(len(bin(new_target))-2)**2 > best_score:
            continue
        best = min(best, simple_precompute(new_target), key= lambda x: sum(x)*len(x))
    return best

def fast_decimate(starter_poly,decimation_factor,path=None):
    size = len(starter_poly)-1
    if path == None:
        path = simple_precompute2(decimation_factor,size)

    # kept a list[int] throughout: MPR takes a coefficient list, and the
    # decimation feeds its own output back in as the next starter
    poly = [int(coefficient) for coefficient in starter_poly]
    F = FeedbackRegister(1,MPR(size,"1"))

    for d in path:
        M = MPR(size,poly)
        M.compile()

        F.fn = M
        F.reset()

        seq = np.array([state[0] for state in F.run(2*size*(d+10))], dtype='uint8')
        decimated_seq = seq[::d]
        _lc, recovered = berlekamp_massey(decimated_seq)
        poly = [int(coefficient) for coefficient in recovered[::-1]] # primal order

    return poly

def generate_primitive_polynomials(base):
    size = len(base)-1

    # precompute scalars:
    components = list(sympy.factorint(2**size-1).items())
    component_moduli = [f**m for f,m in components]
    # order_2 = {(f,m): order(2,f**m) for (f,m) in components}
    # decycle = max(components, key = lambda x: (order_2[x],x))

    exps = []
    paths = []
    for i,(f,m) in enumerate(components):
        # if (f,m) == decycle:
        #     continue

        vec = [1]*(len(components))

        best_exp = None
        best_path = None
        choices = primitive_elements(f,m,lim=100)
        for choice in choices:
            vec[i] = choice
            combined = modular_compose(vec,component_moduli)[0]
            path = simple_precompute2(combined,size,multiples=100)

            if (best_exp == None) or sum(path) < sum(best_path): #type:ignore
                best_exp = combined
                best_path = path

        exps.append(best_exp)
        paths.append(best_path)

    # Use precomputed exponents/paths to cycle:
    seen = set()
    maxs = [f**m-2 for f,m in components if (f,m)]
    curr = [0]*len(maxs)
    idx = len(curr)-1
    poly = base
    while idx >= 0:
        if curr[idx] == maxs[idx]:
            curr[idx] = 0
            idx -= 1
            continue

        if tuple(poly) not in seen:
            seen.add(tuple(poly))
            yield poly

        curr[idx] += 1
        poly = fast_decimate(poly,exps[idx],path=paths[idx])
        idx = len(curr)-1

    # yield final polynomial
    if tuple(poly) not in seen:
        seen.add(tuple(poly))
        yield poly

# Exploratory run. Guarded so that importing this module doesn't start a
# 128-bit primitive-polynomial search, which it previously did and never
# finished -- the module could not be imported at all.
if __name__ == "__main__":
    print('start')
    base = [0]*128
    for i in [0,13,45,54,127]:
        base[i] = 1

    # base = [0]*64
    # for i in [0,13,45,54,127]:
    #     base[i] = 1

    #base = [1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1]

    print(euler_totient(2**16-1))
    x = [p for p in generate_primitive_polynomials(base)]
    print(len(x),num_primitive_polynomials(len(base)-1))
