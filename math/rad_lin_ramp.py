"""
The similarity solution of radial (axisymmetric) linear diffusion equation with linearly increasing injection rate in dimensionless form
"""

import sympy as sp

sp.init_printing()
# %%
r, t, eta = sp.symbols("r t eta", positive=True, real=True)
w, f = sp.Function("w"), sp.Function("f")

pde = sp.Eq(1 / r * sp.Derivative(r * sp.Derivative(w(r,t), r), r), sp.Derivative(w(r, t), t))


# %%
ansatz = t * f(r / (2 * sp.sqrt(t)))

expr = (pde.lhs - pde.rhs).subs(w(r, t), ansatz).doit()
expr = expr.subs(r, 2 * eta * sp.sqrt(t)).doit()  # x -> eta, Subs -> f'(eta)
expr = sp.simplify(expr)             # remove common t^(1/2)

ode = sp.Eq(sp.expand(4 * expr), 0)

# %%
ode

z = sp.symbols("z", positive=True)
g = sp.Function("g")
ode_z = sp.Eq(z*g(z).diff(z, 2) + (1+z)*g(z).diff(z) - g(z), 0)

# verify the polynomial solution
print(sp.simplify(ode_z.lhs.subs(g(z), 1+z).doit()))   # -> 0

# %%
# second solution via reduction of order
eta = sp.symbols("eta", positive=True)
f1 = 1 + eta**2
P = 1/eta + 2*eta
f2 = f1 * sp.Integral(sp.exp(-sp.integrate(P, eta)) / f1**2, eta)
# %%
f2.doit()



