# REYA theory ledger

This document separates proved statements, numerical contracts, and hypotheses
that still need experimental validation.

## Exact continuum model

Let `M` be a closed oriented genus-zero Riemannian surface and let
`u: M -> S²` be an orientation-preserving conformal diffeomorphism. Normalize
surface area to a probability measure `a_M`, and let `mu = u_# a_M` be its
pushforward to the sphere. The choice of `u` is unique only up to an
orientation-preserving Möbius transformation.

For a stable probability measure on `S²`, its conformal barycenter is unique.
Choose a hyperbolic-ball isometry whose boundary action sends that barycenter to
the origin. At the origin, the conformal-barycenter equation is simply

```text
integral x dmu(x) = 0.
```

The remaining Möbius transformations fixing the origin are exactly `SO(3)`.
Consequently, if `F: M -> N` is an orientation-preserving isometry, the two
balanced spherical area measures differ by a rotation.

This is the central reduction. It is exact and does not depend on a mesh.

## Spherical E-Init

For a balanced probability measure `mu` on `S²`, define

```text
E(mu) = integral x x^T dmu(x).
```

If `nu = R_# mu`, then `E(nu) = R E(mu) R^T`. When `E(mu)` has three distinct
eigenvalues, its ordered eigenframe is unique up to coordinate-axis signs. With
orientation fixed, only four sign matrices have positive determinant. Thus the
unknown rotation belongs to a four-element candidate set.

REYA selects among these candidates using the symmetric moment tensors

```text
T_k(mu) = integral x^(tensor k) dmu(x),  k = 3, 4.
```

Only 10 + 15 unique tensor entries are needed. Their multiplicities recover the
full Frobenius tensor norm. In inertia eigen-coordinates, applying a candidate
sign matrix only changes signs of moment entries, so candidate scoring has
constant cost after one linear pass through each input.

For a generic finite measure, the inertia spectrum is simple and the four
candidate signatures are distinct. The exceptional inputs satisfy polynomial
equalities and therefore form a measure-zero set. True geometric symmetries are
not errors: correspondence is genuinely non-identifiable without an additional
feature.

## Why density is automatic

The measure is normalized *original surface area*, not a uniform count of sphere
vertices. Regions compressed by uniformization carry more mass per spherical
area; expanded regions carry less. Therefore weighted moments already integrate
the conformal density. Splitting one quadrature atom into coincident atoms whose
weights sum to the original weight changes none of the moments.

An explicit log conformal-scale feature is retained as an optional finite-mesh
aid, but it is not part of the continuum construction.

## Conditioning constants

Three numbers control the method and are returned as diagnostics:

- barycenter stiffness `kappa = lambda_min(2(I - E(mu)))`;
- inertia eigengap `gamma = min(lambda_2-lambda_1, lambda_3-lambda_2)`;
- candidate margin `rho`, the difference between the best and second-best
  higher-moment scores.

Small `kappa` means mass is approaching an unstable pair of antipodal atoms.
Small `gamma` means second moments do not determine an eigenframe. Small `rho`
means the remaining sign choice is ambiguous. A production API should report,
not conceal, all three cases.

## Perturbation chain

Let `W1(mu, nu) <= epsilon` for probability measures on the unit sphere.

1. First moments differ by at most `epsilon`, because coordinate functions are
   1-Lipschitz.
2. Near a balanced measure, the conformal-centering parameter changes by at
   most `epsilon/kappa + O(epsilon²)` by the implicit-function theorem. The
   induced boundary map changes points by at most
   `2 epsilon/kappa + O(epsilon²)`.
3. Second moments obey
   `||E(mu)-E(nu)||_2 <= 2 epsilon`, since
   `||xx^T-yy^T||_2 <= 2||x-y||` on `S²`.
4. Davis--Kahan then bounds each recovered eigenaxis by a constant times
   `epsilon/gamma`.
5. Order-`k` moments are `k`-Lipschitz under `W1`, by telescoping the tensor
   product. Hence the correct sign remains selected whenever the induced score
   perturbation is less than `rho/2`.

After including centering, the leading rotation error therefore scales as

```text
O(epsilon * (1 + 1/kappa) / gamma).
```

The manuscript must state local hypotheses for the barycenter bound rather than
claiming a global Lipschitz constant near unstable measures.

## Discretization, missing area, and noise

- If every point of a spherical face lies within chordal distance `h` of its
  quadrature atom, moving the face mass to that atom gives `W1 <= h`.
- Removing and renormalizing an area fraction `alpha` perturbs integrals of
  unit-bounded functions by `O(alpha)`; the moment and eigenframe bounds follow
  by substitution.
- Numerical uniformization error enters through the `W1` discrepancy between
  the ideal and computed balanced measures. An extrinsic-noise theorem requires
  a separate stability result for the chosen uniformization backend and must
  not be implied without proof.
- Independent errors add by the triangle inequality, exactly as in E-Init's
  noise/occlusion analysis.

## Non-collapse contract

At continuum level, uniformization is a diffeomorphism and a Möbius map with
ball center norm below one is a diffeomorphism, so their composition cannot
collapse.

At discrete level, the current backend checks every spherical face has positive
oriented solid angle and the total signed area is `4π`. Together with the closed
genus-zero topology this is a strong fail-closed numerical certificate, but the
manuscript should distinguish it from the formal global-injectivity guarantee
provided by exact discrete conformal methods.

