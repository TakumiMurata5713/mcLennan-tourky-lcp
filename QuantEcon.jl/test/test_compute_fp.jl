@testset "Testing compute_fp.jl" begin

    # set up
    mu_1 = 0.2  # 0 is unique fixed point forall x_0 \in [0, 1]

    # (4mu - 1)/(4mu) is a fixed point forall x_0 \in [0, 1]
    mu_2 = 0.3

    # starting points on (0, 1)
    unit_inverval = [0.1, 0.3, 0.6, 0.9]

    # arguments for compute_fixed_point
    kwargs = Dict{Symbol,Any}(:err_tol => 1e-5, :max_iter => 200,
                                      :verbose => true, :print_skip => 30)

    rough_kwargs = Dict{Symbol,Any}(:atol => 1e-4)

    T(x, mu) = 4.0 * mu * x * (1.0 - x)

    # shorthand
    abs_fp(f, i, other) = abs(compute_fixed_point(f, i; kwargs...) - other)

    # convergence inside interval of convergence
    let f(x) = T(x, mu_1)
        for i in unit_inverval
            @test isapprox(abs_fp(f, i, 0.0), 0.0; rough_kwargs...)
        end
    end

    # non convergence outside interval of convergence
    let f(x) = T(x, mu_2)
        for i in unit_inverval
            # none of these should converge to 0
            @test abs_fp(f, i, 0.0) > 1e-4
        end
    end

    # convergence inside interval of convergence
    let f(x) = T(x, mu_2), fp = (4 * mu_2 - 1) / (4 * mu_2)
        for i in unit_inverval
            @test isapprox(abs_fp(f, i, fp), 0.0; rough_kwargs...)
        end
    end

    # non convergence outside interval of convergence
    let f(x) = T(x, mu_1), fp = (4 * mu_1 - 1) / (4 * mu_1)
        for i in unit_inverval
            # none of these should converge to 0
            @test abs_fp(f, i, fp) > 1e-4
        end
    end

    @testset "method=:imitation_game" begin
        ig_kwargs = Dict{Symbol,Any}(:err_tol => 1e-5, :max_iter => 200,
                                     :verbose => 0,
                                     :method => :imitation_game)

        # approximate fixed point within err_tol
        for mu in (mu_1, mu_2, 1.0)  # mu = 1.0: iteration does not converge
            let f(x) = T(x, mu)
                for i in unit_inverval
                    x_star = compute_fixed_point(f, i; ig_kwargs...)
                    @test abs(f(x_star) - x_star) <= 1e-5
                end
            end
        end

        # mu_2: the fixed point in (0, 1)
        let f(x) = T(x, mu_2), fp = (4 * mu_2 - 1) / (4 * mu_2)
            for i in unit_inverval
                @test isapprox(compute_fixed_point(f, i; ig_kwargs...), fp;
                               atol=1e-4)
            end
        end

        # mu = 1: iteration does not converge
        let f(x) = T(x, 1.0)
            x_star = compute_fixed_point(f, 0.1; err_tol=1e-5, max_iter=200,
                                         verbose=0)
            @test abs(f(x_star) - x_star) > 1e-5
        end

        # array input; integer initial condition
        let f(x) = [cos(x[2]), sin(x[1])]  # maps [0, 1]^2 into itself
            for v in ([0.0, 0.0], [1, 1])
                x_star = compute_fixed_point(f, v; ig_kwargs...)
                @test x_star isa Vector{Float64}
                @test maximum(abs, f(x_star) - x_star) <= 1e-5
            end
        end

        # matrix input
        let f(x) = (x .+ [0.5 0.2; 0.1 0.9]) ./ 2
            x_star = compute_fixed_point(f, zeros(2, 2); ig_kwargs...)
            @test size(x_star) == (2, 2)
            @test maximum(abs, f(x_star) - x_star) <= 1e-5
        end

        # max_iter = 1: v itself is returned
        let f(x) = T(x, mu_2)
            @test compute_fixed_point(f, 0.4; ig_kwargs...,
                                      max_iter=1) == 0.4
        end

        # _compute_fixed_point_ig with a custom is_approx_fp
        let f(x) = T(x, mu_2)
            is_approx_fp(x) = abs(f(x) - x) <= 1e-8
            x_star, converged, num_iter = QuantEcon._compute_fixed_point_ig(
                f, 0.4, 200, 0, 1, is_approx_fp
            )
            @test converged
            @test is_approx_fp(x_star)
            @test 1 <= num_iter <= 200

            x_star, converged, num_iter = QuantEcon._compute_fixed_point_ig(
                f, 0.4, 3, 0, 1, is_approx_fp
            )
            @test !converged
            @test num_iter == 3
        end

        # warnings and messages
        let f(x) = T(x, mu_2)
            @test_logs (:warn, "max_iter attained in compute_fixed_point") compute_fixed_point(
                f, 0.4; err_tol=1e-10, max_iter=2, verbose=1,
                method=:imitation_game
            )
        end

        # _solve_imitation_game: warning if Lemke-Howson fails
        let X = [0.4, 0.6], Y = [0.6, 0.48]
            # the first pivot never terminates, so max_iter=1 fails
            msg = "Lemke-Howson did not find a Nash equilibrium of the " *
                  "imitation game (iteration limit reached); " *
                  "the mixed action from the last basis is used"
            @test_logs (:warn, msg) QuantEcon._solve_imitation_game(
                X, Y; max_iter=1
            )
            rho = @test_logs QuantEcon._solve_imitation_game(X, Y)
            @test length(rho) == 2
            @test sum(rho) ≈ 1
        end

        # invalid arguments
        @test_throws ArgumentError compute_fixed_point(x -> x, 0.5;
                                                       method=:foo)
        @test_throws ArgumentError compute_fixed_point(x -> x, 0.5; max_iter=0,
                                                       method=:imitation_game)
    end

end  # @testset
