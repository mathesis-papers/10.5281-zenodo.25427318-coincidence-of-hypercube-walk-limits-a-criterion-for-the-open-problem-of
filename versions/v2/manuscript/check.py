"""Small-cube checks of equation (1) and the bounds in Theorems 2 and 4.
Run with Python 3.9+ and NumPy. Use double precision for matrix projections.
"""
from fractions import Fraction as Q
from math import comb
import numpy as np


def average(matrix, initial):
    # Orthogonal spectral projections give the time average for normal matrices.
    eigen, vec = np.linalg.eig(matrix.astype(complex))
    remaining = set(range(len(eigen)))
    mass = np.zeros(len(eigen))
    while remaining:
        z = eigen[min(remaining)]
        group = sorted(i for i in remaining if abs(eigen[i]-z) < 1e-8)
        remaining.difference_update(group)
        basis = np.linalg.qr(vec[:, group])[0]
        mass += abs(basis @ (basis.conj().T @ initial))**2
    assert abs(mass.sum()-1) < 1e-9
    return mass


def check(weights):
    d = len(weights)-1
    n = 2**d
    w = [Q(h, sum(weights)) for h in weights]
    p = [w[h]/comb(d,h) for h in map(lambda x: bin(x).count('1'), range(n))]
    signs = [[(-1)**bin(x & ((1 << k)-1)).count('1') for x in range(n)]
             for k in range(d+1)]
    rho = [sum(u*v for u,v in zip(row,p)) for row in signs]
    a, b = sum(w[1:-1]), w[-1]
    t = sum(h*(d-h)*w[h] for h in range(d+1))/(d*(d-1)*a) if a else Q(0)
    m = sum(h*w[h] for h in range(d+1))/(d*(a+b)) if a+b else Q(0)
    origin = np.eye(n)[0]
    prob = np.array(p,dtype=float)
    s = np.sqrt(prob)
    shift = [y*n + (x ^ y) for y in range(n) for x in range(n)]
    step = np.kron(2*np.outer(s,s)-np.eye(n),np.eye(n))[shift]
    conv = prob[np.bitwise_xor.outer(np.arange(n),np.arange(n))]
    ct = average(conv,origin)
    dt = average(step,np.kron(s,origin)).reshape(n,n).sum(axis=0)
    for k,row in enumerate(signs):
        collision = gap = Q(0)
        for i in range(d-k+1):
            for j in range(k+1):
                r = rho[i+j]
                if r == rho[i+k-j]:
                    weight = Q(comb(d-k,i)*comb(k,j),n)
                    collision += weight
                    if abs(r) < 1:
                        gap += weight*(1-rho[k])/(2*(1-r*r))
        assert abs(ct @ row-float(collision)) < 1e-9
        assert abs(dt @ row-float(collision-gap)) < 1e-9
        error = gap - collision*(1-rho[k])/2
        assert 0 <= error <= (1-a)**2 + Q(1,d)
        if k == 2:
            assert gap >= t/8
        if k % 2:
            assert m*collision <= 4*gap+(k-1)*t
            assert gap <= Q(4,d)+4*k*collision*m
        else:
            assert gap <= Q(4,d)+2*k*t
    return d+1


cases = [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],
         [1,3,3,1],[8,12,6,1],[3,0,0,1],[1,2,2,1],[1,1,0,4]]
count = sum(check(w) for w in cases)
print(f"d = 3, {len(cases)} shell laws, {count} weights, both walks passed.")

