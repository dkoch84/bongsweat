"""Find the period-N nucleus near a starting coord using Newton's method.

The nucleus c* satisfies f^N(0, c*) = 0 — iterating from z=0 returns exactly to
z=0 after N steps. Newton update:
    c_{k+1} = c_k - f^N(0, c_k) / d/dc f^N(0, c_k)

where dz_{n+1}/dc = 2 z_n dz_n/dc + 1.
"""
from mpmath import mp, mpc, mpf


def find_nucleus(c0_re, c0_im, period, dps=80, tol_exp=-30, max_iter=200):
    mp.dps = dps
    c = mpc(mpf(c0_re), mpf(c0_im))
    tol = mpf(10) ** tol_exp
    for it in range(max_iter):
        z = mpc(0)
        dz = mpc(0)  # dz/dc
        for _ in range(period):
            dz = 2 * z * dz + 1
            z = z * z + c
        # Newton step
        if abs(dz) < mpf(10) ** -50:
            print(f'  iter {it}: derivative singular, stopping')
            break
        delta = z / dz
        c = c - delta
        if abs(delta) < tol:
            print(f'  converged in {it + 1} iters, |delta|={float(abs(delta)):.3e}')
            return c
    print(f'  did not converge in {max_iter} iters, |delta|={float(abs(delta)):.3e}')
    return c


if __name__ == '__main__':
    # Image 6 is at the period-101 mini-Mandelbrot (per Munafo caption).
    print('--- Period 101 nucleus ---')
    c = find_nucleus(
        '-1.7686678628374888126274194700',
         '0.0016455805468202094303259000',
        101, dps=60)
    print(f'  c = {mp.nstr(c.real, 35)}')
    print(f'      + {mp.nstr(c.imag, 35)} i')
    print()

    # Image 4 is "second-order embedded Julia" — period unknown but Munafo
    # says period 2123 is the influencing island for image #5.
    print('--- Period 2123 nucleus (image 5 island) ---')
    c5 = find_nucleus(
        '-1.7686678628374888126274194700',
         '0.0016455805468202094303259000',
        2123, dps=80)
    print(f'  c = {mp.nstr(c5.real, 35)}')
    print(f'      + {mp.nstr(c5.imag, 35)} i')
