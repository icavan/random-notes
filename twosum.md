# How TwoSum Recovers a Rounding Error

Add a small number to 4096, then subtract 4096. You should get the small number back. Try it in 32-bit floating point (FP32).

```python
import numpy as np

a = np.float32(4096)
tick = np.spacing(a) / np.float32(8)
b = np.float32(3) * tick

print(float(b))            # 0.00018310546875
print(float((a + b) - a))  # 0.0
```

The addition rounded away the entire increment. How can **TwoSum** recover it?

The rounded sum alone can't tell us what happened. Adding zero would have given the same answer. **We still have both inputs**, so we can compare what we added with how far the sum actually moved.

## How far did the sum move?

The next FP32 number above 4096 is 4096.00048828125. NumPy's `np.spacing(a)` gives us the gap between them. Divide that gap into eight equal ticks. Only the two endpoints are representable in FP32 at this scale.

![A three-tick increment rounds down to zero ticks and needs a positive correction of three. A five-tick increment rounds up to eight ticks and needs a negative correction of three.](pictures/twosum-rounding.svg)

For our three-tick increment, the stored sum `s` is still 4096. Subtracting `a` from `s` gives zero. The missing part is `b - (s - a)`, or three ticks.

Try five ticks instead. The sum now moves **eight** ticks, so the correction is **minus three**. The same subtraction captures both directions of rounding.

## Why TwoSum checks both inputs

That shortcut assumes the input with the larger magnitude comes first. Swap the inputs and even `s - a` can round. TwoSum checks how much of each input made it into the sum, so either one can be larger.

```python
def two_sum(a, b):
    s = a + b
    b_part = s - a
    a_part = s - b_part
    error = (a - a_part) + (b - b_part)
    return s, error

s, error = two_sum(a, b)
print(float(s), float(error))  # 4096.0 0.00018310546875
assert two_sum(b, a) == (s, error)
```

For our original ordering, `b_part` is zero and `a_part` is 4096. The first difference vanishes. The second gives us all of `b`.

Now put the small number first. The FP32 spacing just **below** 4096 is four ticks, so subtracting three ticks from 4096 rounds to four ticks below it. Watch how the two differences fit together.

| Input order | `a - a_part` | `b - b_part` | Total error |
| --- | ---: | ---: | ---: |
| Large first | 0 ticks | +3 ticks | +3 ticks |
| Small first | −1 tick | +4 ticks | +3 ticks |

The surprising guarantee is that **two FP32 values together represent the exact sum**. Read this equality in real arithmetic.

```math
a + b = s + \mathrm{error}
```

This holds for finite inputs with IEEE round-to-nearest, gradual underflow, and no overflow. The operations must run in the order shown. In a GPU kernel, compiler reassociation can break the guarantee.

## When to add the error back

Adding the correction immediately puts us right back where we started. Wait until the large terms cancel.

```python
print(float((s + error) - a))  # 0.0
print(float((s - a) + error))  # 0.00018310546875
```

This is why a compensated GPU reduction can carry a second accumulator. Each thread saves the rounding errors from its additions. When two threads combine their sums, they also combine their corrections and the new rounding error. The correction accumulator can itself round, so the guarantee for one addition doesn't extend to an arbitrary reduction.

For the proof and a summation algorithm, see Algorithms 3.1 and 4.1 in Ogita, Rump and Oishi's [*Accurate Sum and Dot Product*](https://www.tuhh.de/ti3/paper/rump/OgRuOi05.pdf#page=7).
