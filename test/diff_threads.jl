# Run with `--threads=2` from runtests.jl: on one thread, the race this guards against
# cannot happen.
using Symbolics, Test

@testset "The product rule does not write into a shared product" begin
    @test Threads.nthreads() > 1
    @variables x y
    D = Differential(x)
    # a product of a `BigInt` and `cosh(x)`, whose derivatives alternate between `sinh` and `cosh`
    f = big(2)^64 * cosh(x)
    args = copy(Symbolics.arguments(Symbolics.unwrap(f)))
    expected = [big(2)^64 * sinh(x), big(2)^64 * cosh(x), big(2)^64 * sinh(x)]
    results = Vector{Vector{Bool}}(undef, 200)
    Threads.@threads for i in eachindex(results)
        results[i] = [isequal(expand_derivatives((D^k)(f)), expected[k]) for k in 1:3]
    end
    @test all(all, results)
    @test isequal(f, big(2)^64 * cosh(x))
    @test isequal(Symbolics.arguments(Symbolics.unwrap(f)), args)
    # equal products are one object, so a product in a derivative, as `2x` of `x^2 + 1`, is
    # shared by the tasks too
    for g in (x^2 + 1, x^2 * sin(x) * exp(x))
        expected = [expand_derivatives((D^k)(g)) for k in 1:3]
        results = Vector{Vector{Bool}}(undef, 100)
        Threads.@threads for i in eachindex(results)
            results[i] = [isequal(expand_derivatives((D^k)(g)), expected[k]) for k in 1:3]
        end
        @test all(all, results)
    end
    F = [x * y * sin(x), x^2 * exp(y), sin(x) * cos(y) * x]
    J = Symbolics.jacobian(F, [x, y])
    results = Vector{Bool}(undef, 100)
    Threads.@threads for i in eachindex(results)
        results[i] = isequal(Symbolics.jacobian(F, [x, y]), J)
    end
    @test all(results)
end
