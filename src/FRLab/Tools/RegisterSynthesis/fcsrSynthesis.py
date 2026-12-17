"""2-adic rational approximation: recovering p/q from an observed sequence.

An FCSR emits the 2-adic expansion of a rational p/q with q odd, one bit per
clock. This module runs that backwards -- given a prefix, find the fraction.

See `docs/theory/2-adic-sequences/` for the arithmetic
(the shift on numerators, which fractions are purely periodic, cycle structure),
and `docs/architecture/registers/FCSR Implementation.md` for how a fraction is realized as
a register.
"""
# Uses Python's integers, which are exact at any size, for the 2-adic
# arithmetic: the numerator and denominator grow with the sequence.
# http://cs.engr.uky.edu/~klapper/pdf/fcsr.pdf primarily
# some modifications/ideas taken from https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=1056960
# http://ijns.jalaxy.com.tw/contents/ijns-v21-n1/ijns-2019-v21-n1-p1-6.pdf
# - 2-adic complexity of T-Functions (we can beat them)
from math import ceil

# ── The discrepancy, without a multiplication ───────────────────────────────
#
# With a the integer whose bits are the terms read so far, a_i = a mod
# 2^(i+1), the approximation num/den is right through term i when
#
#     R(num, den) = a_i den - num   is 0 modulo 2^(i+1),
#
# and the algorithm keeps that true of the current approximation, repairing it
# when term i breaks it. Computing R afresh is a product of an (i+1)-bit number
# with den at every term. Instead two quotients of it are carried along:
#
#     res_curr = R(num_curr, den_curr) / 2^i
#     res_prev = R(num_prev, den_prev) / 2^m     (m: the term of the last change)
#
# Both divisions are exact. The current approximation was right through term
# i - 1, so its R is a multiple of 2^i; the previous one was right through
# term m - 1 and wrong at m, so its R is an odd multiple of 2^m. Reading term
# i adds bit 2^i den to each R, hence
#
#     res_curr  <-  res_curr / 2 + bit den_curr      (res_curr is even beforehand)
#     res_prev  <-  res_prev + bit 2^(i-m) den_prev
#
# and the discrepancy at term i is the parity of res_curr. R is linear in
# (num, den), so each repair acts on the residuals as it does on the pair:
# for (num, den) <- d (num_curr, den_curr) + 2^(i-m) (num_prev, den_prev),
# R / 2^i becomes d res_curr + res_prev, an odd number times an odd number
# plus an odd number, which is even: the repaired approximation is right
# through term i. The other repair is the same with the roles of d exchanged.


def BM_FCSR(seq):
    k = 0
    while k < len(seq) and seq[k] == 0:
        k += 1

    # handle all zero case
    if k == len(seq):
        return 1,0,1

    m = k

    num_prev = 0
    den_prev = 1

    num_curr = 2**k
    den_curr = 1

    # through term k the sequence is the integer 2^k: 2^k/1 is exact there,
    # and 0/1 is wrong at term k by 2^k
    res_curr = 0
    res_prev = 1

    for i in range(k+1,len(seq)):
        # read term i into both residuals (see the top of the module)
        bit = int(seq[i])
        res_curr >>= 1
        if bit:
            res_curr += bit * den_curr
            res_prev += bit * (den_prev << (i-m))

        # discrepancy check
        if res_curr & 1:
            scale = 1 << (i-m)
            if phi(num_curr,den_curr) < scale * phi(num_prev,den_prev):
                temp_num = num_curr
                temp_den = den_curr
                temp_res = res_curr

                # scale the current guess
                d = D(scale*num_prev, scale*den_prev, num_curr, den_curr)
                num_curr = d * num_curr + scale * num_prev
                den_curr = d * den_curr + scale * den_prev
                res_curr = d * res_curr + res_prev

                # update previous condition
                num_prev = temp_num
                den_prev = temp_den
                res_prev = temp_res
                m = i
            else:
                # scale previous guess:
                d = D(num_curr, den_curr, scale*num_prev, scale*den_prev)
                num_curr = num_curr + d * scale * num_prev
                den_curr = den_curr + d * scale * den_prev
                res_curr = res_curr + d * res_prev

    # correct signs
    if den_curr < 0:
        den_curr *= -1
        num_curr *= -1

    return FCSR_size(num_curr,den_curr), num_curr, den_curr


# takes an iterator and returns an iterator
def BM_FCSR_iterator(seq, yield_rate):
    seq = enumerate(seq)

    k = 0
    for _, bit in seq:
        if bit != 0:
            break
        k += 1
    else:
        # handle all zero case, as BM_FCSR does
        yield 1,0,1
        return

    m = k

    num_prev = 0
    den_prev = 1

    num_curr = 2**k
    den_curr = 1

    # through term k the sequence is the integer 2^k: 2^k/1 is exact there,
    # and 0/1 is wrong at term k by 2^k
    res_curr = 0
    res_prev = 1

    for i, bit in seq:

        # if it's time, yield:
        if i % yield_rate == 0:
            if den_curr < 0:
                yield (
                    FCSR_size(num_curr * -1,den_curr * -1),
                    num_curr * -1,
                    den_curr * -1
                )
            else:
                yield (
                    FCSR_size(num_curr,den_curr),
                    num_curr,
                    den_curr
                )

        # read term i into both residuals (see the top of the module)
        bit = int(bit)
        res_curr >>= 1
        if bit:
            res_curr += bit * den_curr
            res_prev += bit * (den_prev << (i-m))

        # discrepancy check
        if res_curr & 1:
            scale = 1 << (i-m)
            if phi(num_curr,den_curr) < scale * phi(num_prev,den_prev):
                temp_num = num_curr
                temp_den = den_curr
                temp_res = res_curr

                # scale the current guess
                d = D(scale*num_prev, scale*den_prev, num_curr, den_curr)
                num_curr = d * num_curr + scale * num_prev
                den_curr = d * den_curr + scale * den_prev
                res_curr = d * res_curr + res_prev

                # update previous condition
                num_prev = temp_num
                den_prev = temp_den
                res_prev = temp_res
                m = i
            else:
                # scale previous guess:
                d = D(num_curr, den_curr, scale*num_prev, scale*den_prev)
                num_curr = num_curr + d * scale * num_prev
                den_curr = den_curr + d * scale * den_prev
                res_curr = res_curr + d * res_prev

    # pseudo-return:
    # fix numerator and denominator signs:
    if den_curr < 0:
        yield (
            FCSR_size(num_curr * -1,den_curr * -1),
            num_curr * -1,
            den_curr * -1
        )
    else:
        yield (
            FCSR_size(num_curr,den_curr),
            num_curr,
            den_curr
        )


"""
HELPER METHODS
"""
# Find the appropriate scale factor
# b1/b2 = g is the one that gets scaled.

# Note that the original paper has this implemented incorrectly
# use https://core.ac.uk/download/pdf/82034673.pdf instead

# The factor returned is odd (`odd_round`). BM_FCSR relies on it: its residuals
# stay even after a repair only because an odd number times an odd residual,
# plus an odd residual, is even (see the top of the module).
def D(a1,a2,b1,b2):
    options = []
    if b1 != b2:
        options += list(odd_round(-(a1-a2)/(b1-b2)))
    if b1 != -b2:
        options += list(odd_round(-(a1+a2)/(b1+b2)))
    d = min(options, key = lambda x: phi(x*b1+a1,x*b2+a2))
    return d

def odd_round(x):
    v = ceil(x) // 2 * 2 + 1
    return (v, v-2)

def phi(num,den):
    return max(abs(num),abs(den))

# Determine the FCSR size for this numerator and denominator
def FCSR_size(num,den):
    # 1/1 needs two value cells, not the one the log gives: a positive
    # numerator has a terminating expansion, which needs the feedback left
    # open (den < 2**size - 1), and at size 1 with den == 1 the loop closes.
    # Matches the same case in FCSR.state_from_frac.
    if den == 1 and num == 1:
        return 2

    # In integers, as in FCSR.state_from_frac, which builds the register of
    # this size: num and den are as long as the sequence they came from, past
    # what a float holds exactly. For an integer x >= 1, ceil(log2(x)) is
    # (x - 1).bit_length(), and ceil(log2(|num|/3 + 1)) is the least s with
    # 3 * 2^s >= |num| + 3, which is ceil((|num| + 3) / 3) - 1 written in s bits.
    if  num > 0:
        size = 1 + (max(abs(num), abs(den)) - 1).bit_length()
    else:
        size = max(
            1 + (-(-(abs(num) + 3) // 3) - 1).bit_length(),
            (den - 1).bit_length()
        )
    return size


# alternate sequence generation to debug against
def fcsr_eval(n,d,lim = None):
    i = 0
    while (not lim) or (i < lim):
        i += 1
        a = (n % 2)
        n = (n-d*a) // 2
        yield a
