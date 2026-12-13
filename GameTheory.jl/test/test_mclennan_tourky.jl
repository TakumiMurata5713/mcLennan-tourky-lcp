# ------------------------------------ #
# Testing mclennan_tourky              #
# ------------------------------------ #

using Random
using GameTheory: MTResult, _best_response_selection, _get_action_profile

@testset "mclennan_tourky.jl" begin

    # N-player anti-coordination game: action 1 yields payoff 1, and action 2
    # yields payoff v if all the others play action 1 and 0 otherwise
    function anti_coordination(N, v)
        payoff_array = zeros(fill(2, N)...)
        payoff_array[1, fill(:, N-1)...] .= 1
        payoff_array[2, fill(1, N-1)...] = v
        return NormalFormGame(ntuple(_ -> Player(payoff_array), N))
    end

    # Unique symmetric NE action: (p_star, 1 - p_star)
    p_star(N, v) = 1 / v^(1 / (N-1))

    @testset "anti-coordination game" begin
        for (N, v) in ((2, 2), (3, 2), (4, 3))
            g = anti_coordination(N, v)
            epsilon = 1e-5
            NE, res = mclennan_tourky(g, epsilon=epsilon,
                                      full_output=Val(true))
            @test res isa MTResult{N}
            @test res.converged
            @test res.NE == NE
            @test res.epsilon == epsilon
            @test res.max_iter == 200
            @test res.init == ntuple(_ -> [1., 0.], N)
            @test 1 <= res.num_iter <= res.max_iter
            @test is_nash(g, NE, tol=epsilon)
            for i in 1:N
                @test isapprox(NE[i], [p_star(N, v), 1 - p_star(N, v)],
                               atol=1e-4)
            end
        end
    end

    @testset "values from QuantEcon.py" begin
        # Computed with QuantEcon.py 0.11.2
        g = anti_coordination(3, 2)
        NE, res = mclennan_tourky(g, epsilon=1e-5, full_output=Val(true))
        @test res.num_iter == 18
        for i in 1:3
            @test isapprox(NE[i], [0.7071075439463927, 0.29289245605360725],
                           atol=1e-10)
        end
    end

    @testset "2-player games" begin
        # Matching pennies
        g = NormalFormGame(Player([1 -1; -1 1]), Player([-1 1; 1 -1]))
        epsilon = 1e-6
        NE = mclennan_tourky(g, epsilon=epsilon)
        @test is_nash(g, NE, tol=epsilon)
        @test isapprox_act_profs(NE, ([0.5, 0.5], [0.5, 0.5]))

        # From von Stengel (2007) in Algorithmic Game Theory
        A = [3 3; 2 5; 0 6]
        B = [3 2 3; 2 6 1]
        g = NormalFormGame(Player(A), Player(B))
        NE = mclennan_tourky(g, epsilon=epsilon)
        @test is_nash(g, NE, tol=epsilon)
    end

    @testset "pure Nash equilibrium" begin
        # Prisoners' dilemma: (2, 2) is reached in one iteration
        g = NormalFormGame([(1, 1) (-2, 3); (3, -2) (0, 0)])
        NE, res = mclennan_tourky(g, full_output=Val(true))
        @test NE == ([0., 1.], [0., 1.])
        @test res.converged
        @test res.num_iter == 2

        # init already an equilibrium
        NE, res = mclennan_tourky(g, init=(2, 2), full_output=Val(true))
        @test NE == ([0., 1.], [0., 1.])
        @test res.num_iter == 1
    end

    @testset "init" begin
        g = anti_coordination(3, 2)
        epsilon = 1e-4
        for init in ((1, 2, 1), ([0.5, 0.5], [0.2, 0.8], 2), [1, 1, 1])
            NE, res = mclennan_tourky(g, init=init, epsilon=epsilon,
                                      full_output=Val(true))
            @test res.converged
            @test is_nash(g, NE, tol=epsilon)
        end
        _, res = mclennan_tourky(g, init=([0.5, 0.5], 2, 1),
                                 full_output=Val(true))
        @test res.init == ([0.5, 0.5], [0., 1.], [1., 0.])
    end

    @testset "random games" begin
        rng = MersenneTwister(1234)
        epsilon = 1e-3
        for nums_actions in ((2, 3), (4, 4), (2, 2, 2), (3, 2, 4), (2, 2, 2, 2))
            g = random_game(rng, nums_actions)
            NE, res = mclennan_tourky(g, epsilon=epsilon,
                                      full_output=Val(true))
            @test length(NE) == length(nums_actions)
            for (i, a) in enumerate(NE)
                @test length(a) == nums_actions[i]
                @test all(a .>= -1e-12)
                @test sum(a) ≈ 1
            end
            @test res.converged == is_nash(g, NE, tol=epsilon)
        end
    end

    @testset "max_iter" begin
        g = anti_coordination(3, 2)
        NE, res = mclennan_tourky(g, epsilon=1e-10, max_iter=5,
                                  full_output=Val(true))
        @test !res.converged
        @test res.num_iter == 5
        @test res.max_iter == 5
    end

    @testset "_best_response_selection" begin
        g = anti_coordination(3, 2)
        indptr = [1, 3, 5, 7]
        x = [1., 0., 1., 0., 1., 0.]
        @test _best_response_selection(x, g, indptr) == [0., 1., 0., 1., 0., 1.]
        x = [0., 1., 0., 1., 0., 1.]
        @test _best_response_selection(x, g, indptr) == [1., 0., 1., 0., 1., 0.]
        @test _get_action_profile(x, indptr, Val(3)) ==
            ([0., 1.], [0., 1.], [0., 1.])
    end

    @testset "invalid arguments" begin
        g1 = NormalFormGame(Player([1, 2, 3]))
        @test_throws ArgumentError mclennan_tourky(g1)

        g = anti_coordination(3, 2)
        @test_throws ArgumentError mclennan_tourky(g, init=(1, 1))
        @test_throws ArgumentError mclennan_tourky(g, init=(1, 1, 3))
        @test_throws ArgumentError mclennan_tourky(g, init=(1, 1, [1.]))
        @test_throws ArgumentError mclennan_tourky(g, max_iter=0)
    end

end
