#=
Compute the fixed point of a given operator T, starting from
specified initial condition v.

@author : Spencer Lyon <spencer.lyon@nyu.edu>

@date: 2014-07-05

References
----------

https://lectures.quantecon.org/jl/optgrowth.html

A. McLennan and R. Tourky, "From Imitation Games to Kakutani," 2006.
=#


@doc doc"""
    compute_fixed_point(T, v; err_tol=1e-4, max_iter=100, verbose=2,
                        print_skip=10, method=:iteration)

Compute an approximate fixed point of the function `T`.

The default method `:iteration` repeatedly applies `T`: it approximates
``T^∞ v``, where ``T`` is an operator (function) and ``v`` is an initial guess
for the fixed point, and terminates either when `|T^{k+1}(v) - T^k v| <=
err_tol` or `max_iter` iterations has been exceeded. Provided that ``T`` is a
contraction mapping or similar, the return value will be an approximation to
the fixed point of ``T``.

The method `:imitation_game` uses the "imitation game algorithm" developed by
McLennan and Tourky (2006), which internally constructs a sequence of
two-player games called imitation games and utilizes their Nash equilibria,
computed by the Lemke-Howson algorithm, here formulated as a linear
complementarity problem and solved by a variant of `lcp_lemke`. It finds an
approximate fixed point of `T`, a point ``v^*`` such that
``\max |T(v^*) - v^*| \leq`` `err_tol`, provided `T` is a function that
satisfies the assumptions of Brouwer's fixed point theorem, i.e., a continuous
function that maps a compact and convex set to itself.

# Arguments

- `T::Function`: A function representing the operator ``T``.
- `v::TV`: The initial condition. An object of type `TV` (a number or an
  array).
- `err_tol::Real(1e-4)`: Stopping tolerance for iterations.
- `max_iter::Integer(100)`: Maximum number of iterations.
- `verbose::Integer(2)`: Level of feedback (0 for no output, 1 for warnings only, 2 for warning and convergence messages during iteration).
- `print_skip::Integer(10)`: If `verbose == 2`, how many iterations to apply between print messages.
- `method::Symbol(:iteration)`: Method of computing an approximate fixed
  point, `:iteration` or `:imitation_game`.

# Returns

- `::TV`: The fixed point of the operator `T`. Has type `TV` if `method` is
  `:iteration`; if `method` is `:imitation_game`, it is a floating point
  number or array of the same shape as `v`.

# Examples

```julia
julia> T(x, μ) = 4.0 * μ * x * (1.0 - x);

julia> x_star = compute_fixed_point(x->T(x, 0.3), 0.4);  # (4μ - 1)/(4μ)
Compute iterate 10 with error 0.0023564830444494367
Compute iterate 20 with error 0.0002222571812867391
Converged in 24 steps

julia> x_star
0.16702641162980347
```

With the imitation game algorithm:

```julia
julia> x_star = compute_fixed_point(x->T(x, 0.3), 0.4, verbose=0,
                                    method=:imitation_game);

julia> abs(T(x_star, 0.3) - x_star) <= 1e-4  # err_tol=1e-4
true
```

# References

- A. McLennan and R. Tourky, "From Imitation Games to Kakutani," 2006.
"""
function compute_fixed_point(T::Function,
                            v::TV;
                            err_tol=1e-4,
                            max_iter=100,
                            verbose=2,
                            print_skip=10,
                            method::Symbol=:iteration) where TV

    if !(verbose in (0, 1, 2))
        throw(ArgumentError("verbose should be 0, 1 or 2"))
    end
    if !(method in (:iteration, :imitation_game))
        throw(ArgumentError("method should be :iteration or :imitation_game"))
    end

    if method == :imitation_game
        if max_iter < 1
            throw(ArgumentError("max_iter must be a positive integer"))
        end
        is_approx_fp = x -> Base.maximum(abs, T(x) .- x) <= err_tol
        v_star, _, _ = _compute_fixed_point_ig(T, v, max_iter, verbose,
                                               print_skip, is_approx_fp)
        return v_star
    end

    iterate = 0
    err = err_tol + 1
    while iterate < max_iter && err > err_tol
        new_v = T(v)::TV
        iterate += 1
        err = Base.maximum(abs, new_v - v)
        if verbose == 2
            if iterate % print_skip == 0
                println("Compute iterate $iterate with error $err")
            end
        end
        v = new_v
    end

    if verbose >= 1
        if err > err_tol
            @warn("max_iter attained in compute_fixed_point")
        elseif verbose == 2
            println("Converged in $iterate steps")
        end
    end

    return v
end


@doc raw"""
    _compute_fixed_point_ig(T, v, max_iter, verbose, print_skip, is_approx_fp)

Implement the imitation game algorithm by McLennan and Tourky (2006) for
computing an approximate fixed point of `T`.

Starting with ``x_1 = v`` and ``y_1 = T(x_1)``, set ``x_2 = y_1``, and for
``m = 2, 3, \ldots``, compute ``y_m = T(x_m)`` and set ``x_{m+1} =
\sum_{k=1}^m \rho_k y_k``, where ``\rho`` is player 2's mixed action in the
Nash equilibrium of the imitation game between player 1, who chooses ``i``
with payoff ``-\lVert x_i - y_j \rVert^2``, and player 2, who chooses ``j``
with payoff 1 if ``i = j`` and 0 otherwise. The Nash equilibrium is computed
by the Lemke-Howson algorithm with ``x_m`` as the initial pivot, formulated
as a linear complementarity problem (see `_solve_imitation_game`). The
algorithm terminates when `is_approx_fp(x_m)` is `true` or `m` reaches
`max_iter`.

# Arguments

- `T::Function`: A function representing the operator ``T``.
- `v`: The initial condition, a number or an array.
- `max_iter::Integer`: Maximum number of iterations.
- `verbose::Integer`: Level of feedback (0 for no output, 1 for warnings
  only, 2 for warning and convergence messages during iteration).
- `print_skip::Integer`: If `verbose == 2`, how many iterations to apply
  between print messages.
- `is_approx_fp::Function`: A function `is_approx_fp(x)` that returns `true`
  if `x` is regarded as an approximate fixed point and `false` otherwise.

# Returns

- `x_new`: Approximate fixed point.
- `converged::Bool`: Whether the routine has converged.
- `iterate::Int`: Number of iterations.
"""
function _compute_fixed_point_ig(T::Function, v, max_iter::Integer,
                                 verbose::Integer, print_skip::Integer,
                                 is_approx_fp::Function)
    x_new = float.(v)  # Copy of v (with floating point elements)
    y_new = T(x_new)
    iterate = 1
    converged = is_approx_fp(x_new)

    X = [x_new]
    Y = [y_new]

    while !converged && iterate < max_iter
        if verbose == 2 && iterate % print_skip == 0
            err = Base.maximum(abs, y_new .- x_new)
            println("Compute iterate $iterate with error $err")
        end

        if iterate == 1
            x_new = float.(y_new)
        else
            rho = _solve_imitation_game(X, Y)
            x_new = sum(rho[k] .* Y[k] for k in 1:length(Y))
        end
        y_new = T(x_new)
        iterate += 1
        converged = is_approx_fp(x_new)

        if !converged && iterate < max_iter
            push!(X, x_new)
            push!(Y, y_new)
        end
    end

    if verbose >= 1
        if !converged
            @warn("max_iter attained in compute_fixed_point")
        elseif verbose == 2
            println("Converged in $iterate steps")
        end
    end

    return x_new, converged, iterate
end


const _LCP_STATUS_MSGS = Dict(
    1 => "iteration limit reached",
    2 => "ray termination",
    3 => "numerical difficulties encountered",
)

@doc raw"""
    _solve_imitation_game(X, Y; max_iter=10^6)

Compute player 2's mixed action in a Nash equilibrium of the imitation game
defined by `X = [x_1, ..., x_m]` and `Y = [y_1, ..., y_m]`, by the
Lemke-Howson algorithm with player 1's action `m` as the initial pivot.

In the imitation game, player 1 chooses ``i`` with payoff
``-\lVert x_i - y_j \rVert^2``, shifted by a constant for each ``j`` so
that the payoffs are positive, and player 2 chooses ``j`` with payoff 1 if
``i = j`` and 0 otherwise. Denoting player 1's (shifted) payoff matrix by
``A``, the Nash equilibria are given by the solutions ``z = (x, y)`` of the
linear complementarity problem with

```math
M =
\begin{bmatrix}
0 & -A \\
-I & 0
\end{bmatrix},
\quad
q = \mathbf{1},
```

which is solved by `_lcp_lemke_howson!` with initial pivot `m`. (`lcp_lemke`
cannot be used directly, since it returns the trivial solution ``z = 0`` for
``q \geq 0``.)

# Arguments

- `X::AbstractVector`: Vector of `m` points (numbers or arrays).
- `Y::AbstractVector`: Vector of `m` points of the same shape as those in
  `X`.
- `;max_iter::Integer(10^6)`: Maximum number of pivoting steps.

# Returns

- `rho::Vector{Float64}`: Player 2's mixed action, of length `m`.

A warning is issued if `_lcp_lemke_howson!` fails (iteration limit, ray
termination, or numerical difficulties). By the theory this does not happen
except for the iteration limit or floating point issues; the mixed action
computed from the last basis is returned in that case.
"""
function _solve_imitation_game(X::AbstractVector, Y::AbstractVector;
                               max_iter::Integer=10^6)
    m = length(X)
    n = 2m

    M = zeros(n, n)
    # Player 1's payoffs: -‖x_i - y_j‖², shifted to have minimum 1 in each
    # column j
    for j in 1:m
        for i in 1:m
            M[i, m+j] = -sum(abs2, X[i] .- Y[j])
        end
        min_ = minimum(view(M, 1:m, m+j))
        for i in 1:m
            M[i, m+j] = -(M[i, m+j] - min_ + 1)
        end
    end
    # Player 2's payoffs: identity
    for i in 1:m
        M[m+i, i] = -1
    end
    q = ones(n)

    z = Vector{Float64}(undef, n)
    tableau = Matrix{Float64}(undef, n, 2n+2)
    basis = Vector{Int}(undef, n)
    piv_options = PivOptions(tol_piv=TOL_PIV, tol_ratio_diff=TOL_RATIO_DIFF)
    res = _lcp_lemke_howson!(z, tableau, basis, M, q, m;
                             max_iter=max_iter, piv_options=piv_options)
    if !res.success
        @warn("Lemke-Howson did not find a Nash equilibrium of the " *
              "imitation game ($(_LCP_STATUS_MSGS[res.status])); " *
              "the mixed action from the last basis is used")
    end

    rho = z[m+1:n]
    s = sum(rho)
    if s != 0
        rho ./= s
    end
    return rho
end
