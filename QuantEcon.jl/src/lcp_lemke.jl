#=
Contain a linear complementarity problem (LCP) solver based on Lemke's algorithm.
(Julia translation of quantecon/optimize/lcp_lemke.py)
=#

# From quantecon/optimize/linprog_simplex.py
const _TOL_PIV = 1e-7
const _TOL_RATIO_DIFF = 1e-13

"""
    PivOptions

Struct to hold tolerance values for pivoting.

# Fields

- `tol_piv::Float64`: Pivot tolerance (default=$_TOL_PIV).
- `tol_ratio_diff::Float64`: Tolerance used in the lexicographic pivoting
  (default=$_TOL_RATIO_DIFF).
"""
Base.@kwdef struct PivOptions
    tol_piv::Float64 = _TOL_PIV
    tol_ratio_diff::Float64 = _TOL_RATIO_DIFF
end


"""
    LCPResult

Struct containing the result from `lcp_lemke`.

# Fields

- `z::Vector`: Solution vector.
- `success::Bool`: True if the algorithm succeeded in finding a solution.
- `status::Int`: An integer representing the exit status of the result:
  * 0: Solution found successfully
  * 1: Iteration limit reached
  * 2: Secondary ray termination
  * 3: Numerical difficulties encountered
- `num_iter::Int`: The number of iterations performed.
"""
struct LCPResult{T<:Real}
    z::Vector{T}
    success::Bool
    status::Int
    num_iter::Int
end


@doc doc"""
    lcp_lemke(M, q; d=ones(eltype(M), size(M, 1)), max_iter=10^6,
              piv_options=PivOptions())

Solve the linear complementarity problem

```math
\begin{aligned}
&z \geq 0 \\
&M z + q \geq 0 \\
&z (M z + q) = 0
\end{aligned}
```

by Lemke's algorithm (with the lexicographic pivoting rule).

# Arguments

- `M::AbstractMatrix`: Matrix of size `(n, n)`.
- `q::AbstractVector`: Vector of size `(n,)`.
- `d::AbstractVector`: Covering vector, of size `(n,)`. Must be strictly
  positive. Defaults to the vector of ones.
- `max_iter::Integer(10^6)`: Maximum number of iterations to perform.
- `piv_options::PivOptions`: `PivOptions` instance to set the following
  tolerance values:
  - `tol_piv`: Pivot tolerance (default=$_TOL_PIV).
  - `tol_ratio_diff`: Tolerance used in the lexicographic pivoting
    (default=$_TOL_RATIO_DIFF).

# Returns

- `LCPResult`: Object consisting of the fields:
  - `z::Vector`: Vector of size `(n,)` containing the solution.
  - `success::Bool`: True if the algorithm succeeded in finding a solution.
  - `status::Int`: An integer representing the exit status of the result:
      * 0: Solution found successfully
      * 1: Iteration limit reached
      * 2: Secondary ray termination
      * 3: Numerical difficulties encountered
  - `num_iter::Int`: Number of iterations performed.

# Examples

```julia
julia> M = [1 0 0; 2 1 0; 2 2 1];

julia> q = [-8, -12, -14];

julia> res = lcp_lemke(M, q);

julia> res.success
true

julia> res.z
3-element Vector{Float64}:
 8.0
 0.0
 0.0

julia> w = M * res.z + q
3-element Vector{Float64}:
 0.0
 4.0
 2.0

julia> res.z' * w
0.0
```

# References

- K. G. Murty, Linear Complementarity, Linear and Nonlinear Programming, 1988.
"""
function lcp_lemke(
    M::AbstractMatrix{TM}, q::AbstractVector{TQ};
    d::AbstractVector{TD}=ones(eltype(M), size(M, 1)),
    max_iter::Integer=10^6,
    piv_options::PivOptions=PivOptions()
) where {TM<:Real,TQ<:Real,TD<:Real}
    n = size(M, 1)
    T = float(promote_type(TM, TQ, TD))
    z = Vector{T}(undef, n)
    tableau = Matrix{T}(undef, n, 2n+2)
    basis   = Vector{Int}(undef, n)
    return lcp_lemke!(z, tableau, basis, M, q;
                      d=d, max_iter=max_iter, piv_options=piv_options)
end


"""
    lcp_lemke!(z, tableau, basis, M, q; d=nothing, max_iter=10^6,
               piv_options=PivOptions(), col_buf=nothing, argmins=nothing)

Same as `lcp_lemke`, but allow for passing preallocated arrays `z` (to store
the solution), `tableau` and `basis` (for workspace), and, as keyword
arguments, the covering vector `d` and the workspace vectors `col_buf` and
`argmins`. Each keyword left as `nothing` is allocated internally (`d` as the
vector of ones), lazily, so that the trivial case `q >= 0` allocates none of
them.

If `M` is an `n x n` matrix, `z` must be a `Vector{T}` of length `n`, `tableau`
a `Matrix{T}` of size `(n, 2n+2)`, and `basis` a `Vector{<:Integer}` of length
`n`, where `T<:AbstractFloat`; `col_buf` must be a `Vector{T}` of length `n`,
and `argmins` a `Vector{Int}` of length at least `n`; `argmins` must not alias
`basis`. With `d`, `col_buf`, and `argmins` all supplied, the call performs no
workspace allocations; for machine-float element types such as `Float64`, it
is then allocation-free apart from the small returned `LCPResult` struct,
which is typically also elided on Julia 1.12 and later, so that repeated
solves generate no garbage-collector pressure:

    n = size(M, 1)
    z = Vector{Float64}(undef, n)
    tableau = Matrix{Float64}(undef, n, 2n+2)
    basis = Vector{Int}(undef, n)
    d = ones(n)
    col_buf = Vector{Float64}(undef, n)
    argmins = Vector{Int}(undef, n)
    res = lcp_lemke!(z, tableau, basis, M, q,
                     d=d, col_buf=col_buf, argmins=argmins)
"""
function lcp_lemke!(
    z::Vector{T}, tableau::Matrix{T}, basis::Vector{<:Integer},
    M::AbstractMatrix, q::AbstractVector;
    d::Union{AbstractVector,Nothing}=nothing,
    max_iter::Integer=10^6,
    piv_options::PivOptions=PivOptions(),
    col_buf::Union{Vector{T},Nothing}=nothing,
    argmins::Union{Vector{Int},Nothing}=nothing
) where {T<:AbstractFloat}
    n = size(M, 1)
    @assert size(M, 2) == n "M must be square"
    @assert length(q) == n "q must have length n"
    if d !== nothing
        @assert length(d) == n "d must have length n"
        @assert all(x -> x > 0, d) "d must be strictly positive"
    end

    @assert length(z) == n "z must have length n"
    @assert size(tableau) == (n, 2n+2) "tableau must have size (n, 2n+2)"
    @assert length(basis) == n "basis must have length n"
    if col_buf !== nothing
        @assert length(col_buf) == n "col_buf must have length n"
    end
    if argmins !== nothing
        @assert length(argmins) >= n "argmins must have length at least n"
        # _lex_min_ratio_test! overwrites argmins before basis[pivrow] is
        # read to determine the leaving variable
        @assert !Base.mightalias(argmins, basis) "argmins must not alias basis"
    end

    success = false
    status  = 1
    num_iter = 0

    if all(x -> x >= 0, q)  # Trivial case
        fill!(z, zero(T))
        success = true
        status = 0
        return LCPResult(z, success, status, num_iter)
    end

    # Materialize unsupplied keyword defaults, lazily so that the trivial
    # case above allocates none of them
    d = d === nothing ? ones(T, n) : d
    col_buf = col_buf === nothing ? Vector{T}(undef, n) : col_buf
    argmins = argmins === nothing ? Vector{Int}(undef, n) : argmins

    _initialize_tableau!(tableau, basis, M, q, d)

    art_var = 2n + 1  # Artificial variable
    pivcol = art_var

    # Equivalent to lex_min_ratio_test specialized: the lexicographic tie
    # breaking reduces to taking the largest row index, as the slack
    # columns form the identity matrix. Ties are measured against the
    # minimum ratio found so far, updated on every strictly smaller
    # ratio, so that the row chosen is the last one within the tolerance
    # of the minimum.
    pivrow = 1
    ratio_min = q[1] / d[1]
    @inbounds for i in 2:n
        ratio = q[i] / d[i]
        if ratio < ratio_min  # Smaller
            pivrow = i
            ratio_min = ratio
        elseif ratio <= ratio_min + piv_options.tol_ratio_diff  # Tie
            pivrow = i
        end
    end

    _pivoting!(tableau, pivcol, pivrow, col_buf)
    basis[pivrow], pivcol = pivcol, pivrow + n
    num_iter += 1

    while num_iter < max_iter
        pivrow_found, pivrow, resolved = _lex_min_ratio_test!(
            tableau, pivcol, 1, argmins,
            tol_piv=piv_options.tol_piv,
            tol_ratio_diff=piv_options.tol_ratio_diff
        )

        if !pivrow_found  # Ray termination
            success = false
            status = 2
            break
        end
        if !resolved  # Numerical breakdown: lexicographic tie not broken,
            success = false  # impossible in exact arithmetic
            status = 3
            break
        end

        _pivoting!(tableau, pivcol, pivrow, col_buf)
        basis[pivrow], leaving_var = pivcol, basis[pivrow]
        num_iter += 1

        if leaving_var == art_var  # Solution found
            success = true
            status = 0
            break
        elseif leaving_var <= n
            pivcol = leaving_var + n
        else
            pivcol = leaving_var - n
        end
    end

    _get_solution!(z, tableau, basis)

    return LCPResult(z, success, status, num_iter)
end


"""
    _initialize_tableau!(tableau, basis, M, q, d)

Initialize the `tableau` and `basis` arrays in place.

With covering vector ``d`` and artificial variable ``z0``, the LCP is written
as

``q = w - M z - d z0``

where the variables are ordered as ``(w, z, z0)``. Thus, `tableau[:, 1:n]`
stores ``I``, `tableau[:, n+1:2n]` stores ``-M``, `tableau[:, 2n+1]` stores
``-d``, and `tableau[:, end]` stores ``q``, while `basis` stores 1, ..., n
(variables ``w``).

# Arguments

- `tableau::Matrix{T}`: Empty matrix of size `(n, 2n+2)` to store the tableau.
  Modified in place.
- `basis::Vector{<:Integer}`: Empty vector of size `(n,)` to store the basic
  variables. Modified in place.
- `M::AbstractMatrix`: Matrix of size `(n, n)`.
- `q::AbstractVector`: Vector of size `(n,)`.
- `d::AbstractVector`: Vector of size `(n,)`.

# Returns

- `tableau, basis`: Initialized tableau and basis.
"""
function _initialize_tableau!(tableau::Matrix{T}, basis::Vector{<:Integer},
                              M::AbstractMatrix, q::AbstractVector,
                              d::AbstractVector) where T
    n = size(M, 1)

    @inbounds begin
        for j in 1:n
            for i in 1:n
                tableau[i, j] = 0
            end
        end
        for i in 1:n
            tableau[i, i] = 1
        end

        for j in 1:n
            for i in 1:n
                tableau[i, n+j] = -M[i, j]
            end
        end

        for i in 1:n
            tableau[i, 2n+1] = -d[i]
        end

        for i in 1:n
            tableau[i, end] = q[i]
        end

        for i in 1:n
            basis[i] = i
        end
    end

    return tableau, basis
end


"""
    _get_solution!(z, tableau, basis)

Fetch the solution from `tableau` and `basis`.

# Arguments

- `z::Vector{T}`: Empty vector of size `(n,)` to store the solution. Modified in
  place.
- `tableau::Matrix{T}`: Matrix of size `(n, 2*n+2)` containing the terminal
  tableau.
- `basis::Vector{<:Integer}`: Vector of size `(n,)` containing the terminal
  basis.

# Returns

- `z`: Modified vector storing the solution.
"""
function _get_solution!(z::Vector{T},
                        tableau::Matrix{T},
                        basis::Vector{<:Integer}) where T
    n = length(z)

    @inbounds begin
        fill!(z, zero(T))

        for i in 1:n
            k = basis[i]
            if n+1 <= k <= 2n
                z[k - n] = tableau[i, end]
            end
        end
    end

    return z
end


@doc raw"""
    _lcp_lemke_howson!(z, tableau, basis, M, q, init_pivot; max_iter=10^6,
                       piv_options=PivOptions(), col_buf=nothing,
                       argmins=nothing)

Variant of `lcp_lemke!` for an LCP with ``q \geq 0``, implementing the
Lemke-Howson algorithm in the form of complementary pivoting on the LCP: start
from the trivial basic solution ``z = 0`` (``w = q``) and bring ``z_k`` into
the basis, where ``k`` = `init_pivot`, then perform complementary pivoting
until ``w_k`` or ``z_k`` leaves the basis. No artificial variable is used.

For a two-player normal form game with positive payoff matrices ``A`` (player
1, of size ``m \times n``) and ``B`` (player 2, of size ``n \times m``), let

```math
M =
\begin{bmatrix}
0 & -A \\
-B & 0
\end{bmatrix},
\quad
q = \mathbf{1}.
```

Then this routine is equivalent to the Lemke-Howson algorithm with initial
pivot `init_pivot`, and the normalized `z[1:m]` and `z[m+1:m+n]` form a Nash
equilibrium.

`lcp_lemke!` cannot be used for this purpose, since it returns the trivial
solution ``z = 0`` when ``q \geq 0``, and starts with the artificial variable
instead of ``z_k``. This routine differs from `lcp_lemke!` only in these two
points and in the termination condition.

# Arguments

- `z::Vector{T}`: Vector of length `n` to store the solution. Modified in
  place.
- `tableau::Matrix{T}`: Matrix of size `(n, 2n+2)` for workspace (column
  `2n+1`, for the artificial variable in `lcp_lemke!`, is not used). Modified
  in place.
- `basis::Vector{<:Integer}`: Vector of length `n` for workspace. Modified in
  place.
- `M::AbstractMatrix`: Matrix of size `(n, n)`.
- `q::AbstractVector`: Nonnegative vector of length `n`.
- `init_pivot::Integer`: Index `k` of the variable ``z_k`` that enters the
  basis first, with `1 <= k <= n`.
- `;max_iter::Integer(10^6)`: Maximum number of pivoting steps.
- `;piv_options::PivOptions(PivOptions())`: Tolerance values for pivoting.
- `;col_buf::Union{Vector{T},Nothing}(nothing)`: Workspace vector of length
  `n`, allocated internally if `nothing`.
- `;argmins::Union{Vector{Int},Nothing}(nothing)`: Workspace vector of length
  at least `n`, allocated internally if `nothing`. Must not alias `basis`.

# Returns

- `::LCPResult`: Object with fields `z`, `success`, `status` (0: solution
  found, 1: iteration limit reached, 2: ray termination, 3: numerical
  difficulties encountered), and `num_iter`.

# References

- C. E. Lemke and J. T. Howson, "Equilibrium Points of Bimatrix Games,"
  Journal of the Society for Industrial and Applied Mathematics (1964),
  413-423.
- B. von Stengel, "Equilibrium Computation for Two-Player Games in Strategic
  and Extensive Form," Chapter 3, Algorithmic Game Theory, 2007.
"""
function _lcp_lemke_howson!(
    z::Vector{T}, tableau::Matrix{T}, basis::Vector{<:Integer},
    M::AbstractMatrix, q::AbstractVector, init_pivot::Integer;
    max_iter::Integer=10^6,
    piv_options::PivOptions=PivOptions(),
    col_buf::Union{Vector{T},Nothing}=nothing,
    argmins::Union{Vector{Int},Nothing}=nothing
) where {T<:AbstractFloat}
    n = size(M, 1)
    @assert size(M, 2) == n "M must be square"
    @assert length(q) == n "q must have length n"
    @assert all(x -> x >= 0, q) "q must be nonnegative"
    @assert 1 <= init_pivot <= n "init_pivot must satisfy 1 <= init_pivot <= n"
    @assert length(z) == n "z must have length n"
    @assert size(tableau) == (n, 2n+2) "tableau must have size (n, 2n+2)"
    @assert length(basis) == n "basis must have length n"
    if col_buf !== nothing
        @assert length(col_buf) == n "col_buf must have length n"
    end
    if argmins !== nothing
        @assert length(argmins) >= n "argmins must have length at least n"
        @assert !Base.mightalias(argmins, basis) "argmins must not alias basis"
    end

    col_buf = col_buf === nothing ? Vector{T}(undef, n) : col_buf
    argmins = argmins === nothing ? Vector{Int}(undef, n) : argmins

    # Column 2n+1 (covering vector of the artificial variable) is not used
    _initialize_tableau!(tableau, basis, M, q, ones(T, n))

    success = false
    status = 1
    num_iter = 0

    # Unlike lcp_lemke!, start by bringing z_k (column n + k) into the basis
    pivcol = n + init_pivot

    while num_iter < max_iter
        pivrow_found, pivrow, resolved = _lex_min_ratio_test!(
            tableau, pivcol, 1, argmins,
            tol_piv=piv_options.tol_piv,
            tol_ratio_diff=piv_options.tol_ratio_diff
        )

        if !pivrow_found  # Ray termination
            status = 2
            break
        end
        if !resolved  # Numerical breakdown
            status = 3
            break
        end

        _pivoting!(tableau, pivcol, pivrow, col_buf)
        basis[pivrow], leaving_var = pivcol, basis[pivrow]
        num_iter += 1

        # Unlike lcp_lemke!, terminate when w_k or z_k leaves the basis
        if leaving_var == init_pivot || leaving_var == n + init_pivot
            success = true
            status = 0
            break
        elseif leaving_var <= n
            pivcol = leaving_var + n
        else
            pivcol = leaving_var - n
        end
    end

    _get_solution!(z, tableau, basis)

    return LCPResult(z, success, status, num_iter)
end
