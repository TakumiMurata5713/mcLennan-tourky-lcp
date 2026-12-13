#=
Compute mixed Nash equilibria of an N-player normal form game by applying the
imitation game algorithm by McLennan and Tourky (2006) to the best response
correspondence.

Julia version of QuantEcon.py/mclennan_tourky.py
=#

"""
    MTResult

Result of `mclennan_tourky`.

# Fields

- `NE::NTuple{N,Vector{Float64}}`: Computed (epsilon-)Nash equilibrium.
- `converged::Bool`: Whether the routine has converged.
- `num_iter::Int`: Number of iterations.
- `max_iter::Int`: Maximum number of iterations.
- `init::NTuple{N,Vector{Float64}}`: Initial action profile used, with each
  action represented as a mixed action.
- `epsilon::Float64`: Value of epsilon used.
"""
struct MTResult{N}
    NE::NTuple{N,Vector{Float64}}
    converged::Bool
    num_iter::Int
    max_iter::Int
    init::NTuple{N,Vector{Float64}}
    epsilon::Float64
end


"""
    mclennan_tourky(g; init=nothing, epsilon=1e-3, max_iter=200,
                    full_output=Val(false))

Find one mixed-action epsilon-Nash equilibrium of an N-player normal form
game by the fixed point computation algorithm by McLennan and Tourky (2006).

The algorithm applies the imitation game algorithm (implemented in
QuantEcon.jl's `compute_fixed_point` with `method=:imitation_game`) to a
selection of the best response correspondence, the one that selects the
best response action with the smallest index.

# Arguments

- `g::AbstractNormalFormGame{N}`: N-player normal form game, with `N >= 2`.
- `init`: Initial action profile, a collection of length `N` whose elements
  are pure actions (integers) or mixed actions (vectors). If `nothing`,
  the profile in which every player plays action 1 is used.
- `epsilon::Real`: Value of epsilon-optimality.
- `max_iter::Integer`: Maximum number of iterations.
- `full_output::Union{Val{true},Val{false}}`: If `Val(false)`, only the
  computed Nash equilibrium is returned. If `Val(true)`, the return value is
  `(NE, res)`, where `NE` is the Nash equilibrium and `res` is a `MTResult`
  object.

# Returns

- `NE::NTuple{N,Vector{Float64}}`: Tuple of computed (epsilon-)Nash
  equilibrium mixed actions.
- `res::MTResult`: Object containing information about the computation.
  Returned only when `full_output` is `Val(true)`. See `MTResult` for
  details.

# Examples

Consider the following version of the 3-player "anti-coordination" game,
where action 1 is a safe action which yields payoff 1, while action 2 is a
risky action which yields payoff `v` if no other player plays action 2 and 0
otherwise:

```julia
julia> N, v = 3, 2;

julia> payoff_array = zeros(fill(2, N)...);

julia> payoff_array[1, fill(:, N-1)...] .= 1;

julia> payoff_array[2, fill(1, N-1)...] = v;

julia> g = NormalFormGame(ntuple(_ -> Player(payoff_array), N))
2×2×2 NormalFormGame{3, Float64}:
[:, :, 1] =
 (1.0, 1.0, 1.0)  (1.0, 2.0, 1.0)
 (2.0, 1.0, 1.0)  (0.0, 0.0, 1.0)

[:, :, 2] =
 (1.0, 1.0, 2.0)  (1.0, 0.0, 0.0)
 (0.0, 1.0, 0.0)  (0.0, 0.0, 0.0)
```

This game has a unique symmetric Nash equilibrium, where the equilibrium
action is given by ``(p^*, 1-p^*)`` with ``p^* = 1/v^{1/(N-1)}``:

```julia
julia> p_star = 1/(v^(1/(N-1)))
0.7071067811865475
```

Obtain an approximate Nash equilibrium of this game by `mclennan_tourky`:

```julia
julia> epsilon = 1e-5;  # Value of epsilon-optimality

julia> NE = mclennan_tourky(g, epsilon=epsilon)
([0.7071075439476358, 0.2928924560523642], [0.7071075439476358, 0.2928924560523642], [0.7071075439476358, 0.2928924560523642])

julia> is_nash(g, NE, tol=epsilon)
true
```

Additional information is returned if `full_output` is set `Val(true)`:

```julia
julia> NE, res = mclennan_tourky(g, epsilon=epsilon, full_output=Val(true));

julia> res.converged
true

julia> res.num_iter
18
```

# References

- A. McLennan and R. Tourky, "From Imitation Games to Kakutani," 2006.
"""
function mclennan_tourky(g::AbstractNormalFormGame{N,T};
                         init=nothing,
                         epsilon::Real=1e-3,
                         max_iter::Integer=200,
                         full_output::Union{Val{true},Val{false}}=Val(false)
                         ) where {N,T}
    N >= 2 || throw(ArgumentError("Not implemented for 1-player games"))
    max_iter >= 1 ||
        throw(ArgumentError("max_iter must be a positive integer"))
    g = convert(NormalFormGame, g)
    nums_actions = g.nums_actions

    if init === nothing
        init = ntuple(_ -> 1, Val(N))
    end
    length(init) == N ||
        throw(ArgumentError("init must be of length $N"))
    init_mixed = ntuple(
        i -> _to_mixed_action(init[i], nums_actions[i], i), Val(N)
    )

    indptr = Vector{Int}(undef, N+1)
    indptr[1] = 1
    for i in 1:N
        indptr[i+1] = indptr[i] + nums_actions[i]
    end

    x_init = reduce(vcat, init_mixed)

    is_approx_fp(x) = is_nash(g, _get_action_profile(x, indptr, Val(N)),
                              tol=epsilon)
    br_selection(x) = _best_response_selection(x, g, indptr)

    x_star, converged, num_iter = QuantEcon._compute_fixed_point_ig(
        br_selection, x_init, max_iter, 0, 1, is_approx_fp
    )
    NE = _get_action_profile(x_star, indptr, Val(N))

    return _mt_output(NE, converged, num_iter, max_iter, init_mixed,
                      epsilon, full_output)
end

_mt_output(NE, converged, num_iter, max_iter, init, epsilon, ::Val{false}) =
    NE

_mt_output(NE, converged, num_iter, max_iter, init, epsilon, ::Val{true}) =
    NE, MTResult(NE, converged, num_iter, Int(max_iter), init,
                 Float64(epsilon))


"""
    _to_mixed_action(action, num_actions, i)

Convert player `i`'s action `action` (pure or mixed) to a mixed action
represented by a `Vector{Float64}` of length `num_actions`.
"""
function _to_mixed_action(action::PureAction, num_actions::Integer, i)
    1 <= action <= num_actions || throw(ArgumentError(
        "init[$i] must satisfy 1 <= init[$i] <= $num_actions"
    ))
    return pure2mixed(num_actions, action)
end

function _to_mixed_action(action::AbstractVector{<:Real},
                          num_actions::Integer, i)
    length(action) == num_actions || throw(ArgumentError(
        "init[$i] must have length $num_actions"
    ))
    return Vector{Float64}(action)
end


"""
    _best_response_selection(x, g, indptr)

Selection of the best response correspondence of `g` that selects the best
response action with the smallest index when there are ties, where the
input and output are flattened action profiles.

# Arguments

- `x::Vector{Float64}`: Flattened action profile, of length
  `sum(g.nums_actions)`.
- `g::NormalFormGame{N}`: N-player normal form game.
- `indptr::Vector{Int}`: Vector of `N+1` integers such that player `i`'s
  mixed action is `x[indptr[i]:indptr[i+1]-1]`.

# Returns

- `out::Vector{Float64}`: Flattened profile of the best response actions,
  each represented as a mixed action.
"""
function _best_response_selection(x::Vector{Float64},
                                  g::NormalFormGame{N},
                                  indptr::Vector{Int}) where N
    out = zeros(length(x))
    action_profile = _get_action_profile(x, indptr, Val(N))

    for i in 1:N
        opponents_actions = N == 2 ? action_profile[3-i] :
                            get_opponents_actions(action_profile, i)
        a = best_response(g.players[i], opponents_actions)
        out[indptr[i]+a-1] = 1
    end

    return out
end


"""
    _get_action_profile(x, indptr, Val(N))

Obtain a tuple of mixed actions from a flattened action profile.

# Arguments

- `x::Vector{Float64}`: Flattened action profile.
- `indptr::Vector{Int}`: Vector of `N+1` integers such that player `i`'s
  mixed action is `x[indptr[i]:indptr[i+1]-1]`.

# Returns

- `action_profile::NTuple{N,Vector{Float64}}`: Tuple of N mixed actions.
"""
_get_action_profile(x::Vector{Float64}, indptr::Vector{Int},
                    ::Val{N}) where {N} =
    ntuple(i -> x[indptr[i]:indptr[i+1]-1], Val(N))
