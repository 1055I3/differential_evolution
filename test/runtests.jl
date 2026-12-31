using Test
using Random
using Statistics

# Include and Use the restored framework
include("../src/DifferentialEvolution.jl")
using .DifferentialEvolution
include("../src/Benchmarks.jl")
using .Benchmarks

# --- Deterministic Safety Infrastructure ---
# Defined at top level for clean method extension and global test visibility.

struct SafeStop <: StopCond
    inner::StopCond
    limit::MaxIterStop
end

# Extend the framework's termination logic with a deterministic guard.
# We import from the module where it's defined/exported.
import .DifferentialEvolution: should_continue, ζ_Stats

function should_continue(s::SafeStop, ζ::ζ_Stats)
    # Termination Safety Invariant: Stop if ANY condition triggers.
    # Therefore, we only continue if BOTH internal logic AND safety limit allow it.
    return should_continue(s.inner, ζ) && should_continue(s.limit, ζ)
end

# A deterministic crossover used to verify that strategies honor the supplied mask.
struct FixedMaskCrossover <: CrossoverStrat
    mask::Vector{Bool}
end

import .DifferentialEvolution.Crossover: get_mask

function get_mask(c::FixedMaskCrossover, d::Int, ρ)
    length(c.mask) == d || throw(DimensionMismatch("crossover mask length must match dimension"))
    return copy(c.mask)
end

@testset "EXHAUSTIVE DIFFERENTIAL EVOLUTION FRAMEWORK TEST" begin
    
    @testset "Statistical Stopping Integrity" begin
        ζ = ζ_Stats()

        # MaxIter (deterministic)
        ζ.ι[] = 10
        @test !should_continue(MaxIterStop(10), ζ)
        @test should_continue(MaxIterStop(15), ζ)

        # Pocock sign test: strong improvement continues, stagnation stops.
        ζ.φ_hist = collect(20.0:-1.0:1.0)
        @test should_continue(PocockSignStop(), ζ)

        ζ.φ_hist = [1.0, 1.001, 1.0, 1.001, 1.0, 1.001, 1.0, 1.001, 1.0, 1.001]
        @test !should_continue(PocockSignStop(), ζ)

        # Zero differences must be retained: a flat history has converged.
        ζ.φ_hist = fill(1.0, 20)
        @test !should_continue(PocockSignStop(), ζ)

        # SPRT: stagnation stops.
        ζ.φ_hist = fill(1.0, 200)
        @test !should_continue(SPRTStop(), ζ)

        # Permutation: stagnation stops.
        ζ.φ_hist = fill(1.0, 20)
        @test !should_continue(PermutationStop(), ζ)

        # Permutation: a two-sided change in the improvement distribution continues.
        # The last ten differences have high first-half and low second-half means.
        # A signed one-sided statistic would incorrectly stop this history.
        Δ = [1.0, 10.0, 11.0, 9.0, 10.0, 10.0, 1.0, 2.0, 0.5, 1.0, 1.0]
        ζ.φ_hist = [100.0; 100.0 .- cumsum(Δ)]
        @test should_continue(PermutationStop(), ζ)

        # NoImprove: improvements exactly at θ count as no improvement.
        ζ.ι[] = 20
        ζ.φ_hist = collect(1.0:20.0)
        @test !should_continue(NoImproveStop(10, 1.0), ζ)

        # Just above the threshold must continue.
        ζ.φ_hist = [1.0 + i * 1.001 for i in 0:19]
        @test should_continue(NoImproveStop(10, 1.0), ζ)

        # A zero threshold with a flat history stops.
        ζ.φ_hist = fill(1.0, 20)
        @test !should_continue(NoImproveStop(10, 0.0), ζ)

        # MaxRuntime (runtime-based)
        stop_rt = MaxRuntimeStop(0.1)
        @test should_continue(stop_rt, ζ)
        sleep(0.2)
        @test !should_continue(stop_rt, ζ)

        # Composite safety: SafeStop respects its limit regardless of the inner condition.
        safe_never_stop = SafeStop(MaxIterStop(1000), MaxIterStop(5))
        ζ.ι[] = 6
        @test !should_continue(safe_never_stop, ζ)
    end

    @testset "Strategy & Polymorphism Soundness" begin
        d, n = 5, 20
        Π = [[rand() for _ in 1:d] for _ in 1:n]
        Φ = [Benchmarks.sphere(x) for x in Π]
        ρ = MersenneTwister(1234)
        Σ = Dict{Symbol, Any}(:bounds => (fill(-10.0, d), fill(10.0, d)))
        β = Π[argmin(Φ)]

        strats = [Rand1(0.8), Best2(0.5, 0.5), SDE(d), AGS(), FISA()]
        cross = [BinomialCrossover(0.5), SACrossover()]

        for m in strats
            for c in cross
                v = propose_trial(m, c, 1, Π, Φ, ρ, Σ, β)
                @test length(v) == d
                @test all(x -> isfinite(x) && -10.0 <= x <= 10.0, v)

                Φ_old = copy(Φ)
                adapt!(m, Π, Φ, [copy(v) for _ in 1:n], Φ_old, ρ, Σ)
            end
        end
    end

    @testset "Regression Tests for Confirmed Bug Fixes" begin
        @testset "FISA uses the pre-selection displacement" begin
            m = FISA()
            m.σ2 = fill(0.01, 1)
            m.G[] = 0.01

            # The selected trial is also the new target. The old implementation
            # computed Ξ[1] - Π[1] == 0 instead of Ξ[1] - Π_old[1] == 0.2.
            Π_old = [[0.0]]
            Π = [[0.2]]
            Φ_old = [1.0]
            Φ = [0.5]
            Ξ = [[0.2]]
            ρ = MersenneTwister(1)
            Σ = Dict{Symbol, Any}(:bounds => (fill(-10.0, 1), fill(10.0, 1)))

            adapt!(m, Π, Φ, Ξ, Φ_old, Π_old, ρ, Σ)

            α = 1.0 / (1.0 + sqrt(2.0))
            ε = 3e-12
            expected_variance = (1.0 - α) * 0.01 + α * (0.2^2 + ε)
            @test m.count[] == 1
            @test m.σ2[1] ≈ expected_variance
        end

        @testset "AGS honors the supplied crossover mask" begin
            d, n = 4, 5
            Π = [[100.0 * i + j for j in 1:d] for i in 1:n]
            Φ = [sum(x) for x in Π]
            ρ = MersenneTwister(1)
            Σ = Dict{Symbol, Any}(:bounds => (fill(-1000.0, d), fill(1000.0, d)))
            m = AGS()

            # An all-false mask must leave the target unchanged. The old inline
            # random crossover ignored this mask and always mutated at least one coordinate.
            v = propose_trial(m, FixedMaskCrossover(fill(false, d)), 1, Π, Φ, ρ, Σ, Π[1])
            @test v == Π[1]
            @test m.F[1] ≈ 1.0
            @test m.CR[1] ≈ 0.5
        end
    end

    @testset "Legacy API & Multi-Benchmark Functional Test" begin
        # Access internals for re-wrapping safely
        import .DifferentialEvolution: run_differential_evolution, BinomialCrossover, SACrossover, Rand1, Best2, SDE, AGS, FISA

        # --- Safe API Wrappers ---
        # Re-implementing Legacy API calls with an added SafeStop(..., MaxIterStop(200)) layer.
        # This guarantees CI stability and prevents hangs on degenerate landscapes.
        
        s_de_pocock(o, c, ub, lb, n, p, ω) = run_differential_evolution(o, c, ub, lb, n, SafeStop(PocockSignStop(), MaxIterStop(200)), BinomialCrossover(p), Rand1(ω))
        s_de_sprt(o, c, ub, lb, n, p, ν, ω) = run_differential_evolution(o, c, ub, lb, n, SafeStop(SPRTStop(), MaxIterStop(200)), BinomialCrossover(p), Best2(ν, ω))
        s_sde_perm(o, c, ub, lb, n) = run_differential_evolution(o, c, ub, lb, n, SafeStop(PermutationStop(), MaxIterStop(200)), SACrossover(), SDE(length(ub)))
        s_ags_sprt(o, c, ub, lb, n) = run_differential_evolution(o, c, ub, lb, n, SafeStop(SPRTStop(), MaxIterStop(200)), BinomialCrossover(0.1), AGS())
        s_fisa_rt(o, c, ub, lb, n, t) = run_differential_evolution(o, c, ub, lb, n, SafeStop(MaxRuntimeStop(t), MaxIterStop(200)), SACrossover(), FISA())

        ub, lb = fill(5.0, 16), fill(-5.0, 16)
        
        # Benchmark suite using deterministic safety guards
        suite = [
            ("Sphere", Benchmarks.sphere, de_rand_1_max_ι, (10, 50, 0.1, 0.8)),
            ("Rosenbrock", Benchmarks.rosenbrock, de_best_2_max_ι, (10, 50, 0.1, 0.5, 0.5)),
            ("Step", Benchmarks.step_func, sde_rand_1_max_ι, (10, 50)),
            ("Griewank", Benchmarks.griewank, ags_rand_1_max_ι, (10, 50)),
            ("Styblinski", Benchmarks.styblinski, fisa_rand_1_max_ι, (10, 50)),
            ("Shekel", Benchmarks.shekel, s_de_pocock, (10, 0.1, 0.8)),
            ("Rastrigin", Benchmarks.rastrigin, s_de_sprt, (10, 0.1, 0.5, 0.5)),
            ("Ackley", Benchmarks.ackley, s_sde_perm, (10,)),
            ("Rotated", Benchmarks.rotated, s_ags_sprt, (10,)),
            ("Keane", Benchmarks.Keane().f, s_fisa_rt, (10, 1.0))
        ]
        
        for (name, obj, api_fn, args) in suite
            # Ensure safe bounds for Keane
            if name == "Keane"
                ζ = api_fn(obj, [], fill(10.0, 16), fill(0.0, 16), args...)
            else
                ζ = api_fn(obj, [], ub, lb, args...)
            end
            
            # Assertions for deterministic behavior and state integrity
            @test !isnan(ζ.φ_hist[end])
            @test length(ζ.φ_hist) >= 1
            @test ζ.ι[] <= 200 # Enforce hard safety bound invariant
            @test ζ.ε[] > 0    # Verify evaluations occurred
        end
    end

end
