using ChainRules,
    ChainRulesCore, ChainRulesTestUtils, GPUArraysCore, JLArrays, LinearAlgebra, Test

struct FooTwoField
    x::Float64
    y::Float64
end
 

@testset "getfield" begin
   test_frule(getfield, FooTwoField(1.5, 2.5), :x, check_inferred=false)
    
    test_frule(getfield, (; a=1.5, b=2.5), :a, check_inferred=false)
    test_frule(getfield, (; a=1.5, b=2.5), 2)

    test_frule(getfield, (1.5, 2.5), 2)
    test_frule(getfield, (1.5, 2.5), 2, true)
end

@testset "getindex" begin
    @testset "getindex(::Tuple, ...)" begin
        x = (1.2, 3.4, 5.6)
        x2 = (rand(2), (a=1.0, b=x))
        
        # don't test Forward because this will be handled by lowering to getfield
        # Reverse
        test_rrule(getindex, x, 2)
        @test_skip test_rrule(getindex, x2, 1, check_inferred=false)  # method ambiguity, maybe fixed by https://github.com/JuliaDiff/ChainRulesTestUtils.jl/pull/253
    
        test_rrule(getindex, x, 2:3; check_inferred=false)
        test_rrule(getindex, x, [1, 1, 2], check_inferred=false)
        test_rrule(getindex, x2, 1:2, check_inferred=false)
        
        test_rrule(getindex, x, :)
    end
    
    @testset "getindex(::Matrix{<:Number}, ...)" begin
        x = [1.0 2.0 3.0; 10.0 20.0 30.0]
        
        @testset "forward mode" begin
            test_frule(getindex, x, 2)
            test_frule(getindex, x, 2, 1)
            test_frule(getindex, x, CartesianIndex(2, 3))

            test_frule(getindex, x, 2:3)
            test_frule(getindex, x, (:), 2:3)
        end

        @testset "single element" begin
            test_rrule(getindex, x, 2)
            test_rrule(getindex, x, 2, 1; check_inferred=false)
            test_rrule(getindex, x, 2, 2; check_inferred=false)

            test_rrule(getindex, x, CartesianIndex(2, 3); check_inferred=false)
        end

        @testset "slice/index positions" begin
            test_rrule(getindex, x, 2:3)
            test_rrule(getindex, x, 3:-1:2)
            test_rrule(getindex, x, [3,2])
            test_rrule(getindex, x, [2,3])

            test_rrule(getindex, x, 1:2, 2:3)
            test_rrule(getindex, x, (:), 2:3)

            test_rrule(getindex, x, 1:2, 1)
            test_rrule(getindex, x, 1, 1:2)

            test_rrule(getindex, x, 1:2, 2:3)
            test_rrule(getindex, x, (:), 2:3)

            test_rrule(getindex, x, (:), (:))
            test_rrule(getindex, x, (:))
        end

        @testset "masking" begin
            test_rrule(getindex, x, trues(size(x)))
            test_rrule(getindex, x, trues(length(x)))

            mask = falses(size(x))
            mask[2,3] = true
            mask[1,2] = true
            test_rrule(getindex, x, mask)

            test_rrule(getindex, x, [true, false], (:))
        end

        @testset "By position with repeated elements" begin
            test_rrule(getindex, x, [2, 2])
            test_rrule(getindex, x, [2, 2, 2])
            test_rrule(getindex, x, [2,2], [3,3])
        end
    end
    
    @testset "getindex for structured arrays" begin
        test_frule(getindex, Diagonal(rand(3)), 1)
        test_frule(getindex, Symmetric(rand(3, 3)), 2, 3)
        
        test_rrule(getindex, Diagonal(rand(3)), 1)
        @test_skip test_rrule(getindex, Diagonal(rand(3)), 2, :)  # https://github.com/JuliaDiff/ChainRulesTestUtils.jl/issues/260
        dgrad = rrule(getindex, Diagonal(rand(3)), 2, :)[2]([1,2,3])[2]
        @test unthunk(dgrad) ≈ Diagonal([0, 2, 0])
        
        test_rrule(getindex, Symmetric(rand(3, 3)), 2, 2; check_inferred=false)  # Infers to Any
        test_rrule(getindex, Symmetric(rand(3, 3)), 2, 3; check_inferred=false)
        sgrad = rrule(getindex, Symmetric(rand(3, 3)), 2, 3)[2](1.0)[2]
        @test unthunk(sgrad) ≈ [0 0 0; 0 0 1/2; 0 1/2 0]
    end
    
    @testset "getindex(::Array{<:Array})" begin
        test_frule(getindex, [rand(2) for _ in 1:3], 1)
        test_frule(getindex, [rand(2) for _ in 1:3], 2:3)
        test_frule(getindex, [rand(2) for _ in 1:3], [true, false, true])
        
        test_rrule(getindex, [rand(2) for _ in 1:3], 1; check_inferred=false)
        test_rrule(getindex, [rand(2) for _ in 1:3], 2:3; check_inferred=false)
        test_frule(getindex, [rand(2) for _ in 1:3], [true, false, true]; check_inferred=false)
    end
    
    @testset "getindex(::Array{<:Weird})" begin
        xfix = [Base.Fix1(*, pi), Base.Fix1(^, ℯ), Base.Fix1(/, -1)]
        dxfix = [Tangent{Base.Fix1}(; x = i/10) for i in 1:3]
        # test_frule(getindex, xfix ⊢ dxfix, 1)
        # test_rrule(getindex, xfix ⊢ dxfix, 1)
        
        dx1 = unthunk(rrule(getindex, xfix, 1)[2](dxfix[1])[2])
        @test dx1[1] == dxfix[1]
        @test iszero(dx1[2])
        
        dx23 = unthunk(rrule(getindex, xfix, 2:3)[2](dxfix[2:3])[2])
        @test iszero(dx23[1])
        @test dx23[3] == dxfix[3]
    end

    @testset "second derivatives: ∇getindex" begin
        ∇getindex = ChainRules.∇getindex
        # Forward, scalar result
        test_frule(∇getindex, rand(2, 3), rand(), 3)
        test_frule(∇getindex, rand(2, 3), rand()+im, 2, 1)
        # array result
        test_frule(∇getindex, rand(2, 3), rand(2), 4:5)
        test_frule(∇getindex, rand(2, 3), rand(3), 1, :)
        test_frule(∇getindex, rand(2, 3), rand(1, 2), [CartesianIndex(2, 1) CartesianIndex(2, 2)]  ⊢ NoTangent())
        test_frule(∇getindex, rand(2, 3), rand(3), Bool[1 0 1; 0 1 0])
        # arrays of arrays
        test_frule(∇getindex, [rand(2) for _ in 1:3], rand(2), 3)
        test_frule(∇getindex, [rand(2) for _ in 1:3], [rand(2), rand(2)], 1:2)

        # Reverse, scalar result
        test_rrule(∇getindex, rand(2, 3), rand(), 3; check_inferred=false)
        test_rrule(∇getindex, rand(2, 3), rand()+im, 2, 1; check_inferred=false)
        # array result
        test_rrule(∇getindex, rand(2, 3), rand(2), 4:5; check_inferred=false)
        test_rrule(∇getindex, rand(2, 3), rand(3), 1, :; check_inferred=false)
        test_rrule(∇getindex, rand(2, 3), rand(1, 2), [CartesianIndex(2, 1) CartesianIndex(2, 2)]  ⊢ NoTangent(); check_inferred=false)
        test_rrule(∇getindex, rand(2, 3), rand(3), Bool[1 0 1; 0 1 0]; check_inferred=false)
        # arrays of arrays
        test_rrule(∇getindex, [rand(2) for _ in 1:3], rand(2), 3; check_inferred=false)
        test_rrule(∇getindex, [rand(2) for _ in 1:3], [rand(2), rand(2)], 1:2; check_inferred=false)
    end

    @testset "getindex(::AbstractGPUArray)" begin
        x_23_gpu = jl(rand(2, 3))  # using JLArrays, loaded for @gpu in test_helpers.jl
    
        # Scalar indexing, copied from:  @macroexpand @allowscalar A[i]
        @test_skip begin  # This gives 
          y1, bk1 = rrule(CFG, Base.task_local_storage, () -> x_23_gpu[1], :ScalarIndexing, ScalarAllowed)
          @test y1 == @allowscalar x_23_gpu[1]
        end
        @test_skip begin
          bk1(1.0) # This gives a StackOverflowError! Or gives zero in global scope.
          true
        end
        # But this works, and calls the rule:
        # Zygote.gradient(x -> @allowscalar(x[1]), jl(rand(3)))[1]

        y2, bk2 = rrule(getindex, x_23_gpu, :, 2:3)  # fast path, just broadcast .+=
        @test unthunk(bk2(jl(ones(2,2)))[2]) == jl([0 1 1; 0 1 1])

        y3, bk3 = rrule(getindex, x_23_gpu, 1, [1, 1, 2])  # repeated indices, summed on the host
        @test Array(y3) == Array(x_23_gpu)[1, [1, 1, 2]]
        @test unthunk(bk3(jl(ones(3)))[2]) == jl([2 1 0; 0 0 0])
    end

    @testset "getindex(::AbstractGPUArray) with index arrays" begin
        fallback = which(ChainRules.∇getindex!, Tuple{AbstractGPUArray,Any,Vararg{Any}})
        function uses_fallback(x, dy, inds)
            plain = Base.to_indices(x, inds)
            return which(ChainRules.∇getindex!, typeof((jl(x), jl(dy), plain...))) ==
                   fallback
        end
        cases = [
            # repeated
            (rand(2, 3), (:, [3, 1, 3])),
            (rand(Float32, 2, 3), ([2, 2, 1], 2:3)),
            (rand(2, 3), ([1, 6, 1],)),
            (rand(4, 3), ([1 2; 2 1], :)),
            (rand(4, 5, 2), (:, [5, 5], 2)),
            (rand(2, 3), (:, StepRangeLen(2, 0, 3))),
            (rand(ComplexF64, 2, 3), (:, Int32[3, 1, 3])),
            (rand(Float16, 2, 3), (1, [3, 1, 3])),
            # unique
            (rand(2, 3), (:, [3, 1])),
            (rand(4, 5), (:, 1:2:5)),
            (rand(3, 2), ([2 1], :)),
            (rand(ComplexF32, 3, 4), (3:-1:1, [4, 2])),
            # empty
            (rand(2, 3), (:, Int[])),
            (rand(2, 3), (Int[], [1, 1])),
        ]
        for (x, inds) in cases, gpu_inds in (false, true)
            inds_ = gpu_inds ? map(i -> i isa Array ? jl(i) : i, inds) : inds
            y, back = rrule(getindex, x, inds...)
            dy = rand(eltype(y), size(y))
            dx = unthunk(back(dy)[2])
            y_gpu, back_gpu = rrule(getindex, jl(x), inds_...)
            @test Array(y_gpu) == y
            for dy_gpu in (jl(dy), dy)  # cotangent on the device, and on the host
                dx_gpu = back_gpu(dy_gpu)[2]
                @test Array(unthunk(dx_gpu)) ≈ dx
                @test Array(dx_gpu.add!(jl(ones(eltype(x), size(x))))) ≈ dx .+ 1
            end
            @test !uses_fallback(x, dy, inds_)
        end
        # a cotangent wrapping a device array
        x, idx = rand(3, 4), [4, 1, 4]
        dy = rand(3, 3)
        dx = unthunk(rrule(getindex, x, :, idx)[2](dy)[2])
        @test Array(unthunk(rrule(getindex, jl(x), :, idx)[2](jl(Matrix(dy'))')[2])) ≈ dx
        # an isbits cotangent, e.g. a reshaped range, with unique and with repeated indices
        for idx in ([4, 1], [4, 1, 4])
            dy_bits = reshape(1.0:(3 * length(idx)), 3, length(idx))
            @test isbits(dy_bits)
            dx = unthunk(rrule(getindex, x, :, idx)[2](collect(dy_bits))[2])
            @test Array(unthunk(rrule(getindex, jl(x), :, idx)[2](dy_bits)[2])) ≈ dx
        end
        # these still copy everything to the CPU
        for (x, inds) in [
            (rand(2, 3), (:, [true, false, true])),
            (rand(2, 3), ([CartesianIndex(1, 1), CartesianIndex(1, 1)],)),
        ]
            y, back = rrule(getindex, x, inds...)
            dy = rand(size(y)...)
            @test Array(unthunk(rrule(getindex, jl(x), inds...)[2](jl(dy))[2])) ≈
                unthunk(back(dy)[2])
            @test uses_fallback(x, dy, inds)
        end
    end

    @testset "_dedup_index" begin
        @test ChainRules._dedup_index(3) == (3:3, 1)
        @test ChainRules._dedup_index(2:4) == (2:4, Base.OneTo(3))
        u, pos = ChainRules._dedup_index([5 2; 5 7])
        @test u == [5, 2, 7]
        @test pos == [1 2; 1 3]  # column-major order
        u, pos = ChainRules._dedup_index(StepRangeLen(2, 0, 3))
        @test u == [2]
        @test pos == [1, 1, 1]
    end

    @testset "getindex(::Array{<:AbstractGPUArray})" begin
        x_gpu = jl(rand(1))
        y, back = rrule(getindex, [x_gpu], 1)
        @test y === x_gpu
        dxs_gpu = unthunk(back(jl([1.0]))[2])
        @test dxs_gpu == [jl([1.0])]
    end

    @testset "∇getindex! does not allocate" begin
        function allocs_∇getindex!(dx, dy, inds::Vararg{Any,N}) where {N}
            ChainRules.∇getindex!(dx, dy, inds...)  # compile
            return @allocated ChainRules.∇getindex!(dx, dy, inds...)
        end
        dx = zeros(3, 4)
        @test allocs_∇getindex!(dx, rand(3), Base.to_indices(dx, (:, 2))...) == 0
        @test allocs_∇getindex!(dx, rand(2, 2), 2:3, 1:2) == 0
        @test allocs_∇getindex!(dx, 1.0, 2, 3) == 0
    end

    @testset "add! agrees with unthunk" begin
        function test_add!(x, dy, inds...; f=getindex, acc=zero(x))
            dx = rrule(f, x, inds...)[2](dy)[2]
            @test dx.add!(copy(acc)) == acc + unthunk(dx)
        end

        x, x32 = [1.0, 2.0, 3.0], Float32[1, 2, 3]
        # projection to real numbers
        test_add!(x, 1.0 + 2.0im, 1)
        test_add!(x, [1.0im, 2.0im], 1:2)
        test_add!(x, fill(1.0 + 2.0im), 2; f=view)
        test_add!(x, [1.0im, 2.0im], 1:2; f=view)
        # projection to Float32, with exactly representable values for repeated indices
        test_add!(x32, 0.1, 2; acc=zeros(3))
        test_add!(x32, [0.1, 0.2], 2:3; acc=zeros(3))
        test_add!(x32, [0.5, 0.25, 1.0], [2, 2, 1]; acc=zeros(3))
        test_add!(x32, [0.1, 0.2], [true, false, true]; acc=zeros(3))
        test_add!(rand(Float32, 2, 3), 0.1, CartesianIndex(2, 3); acc=zeros(2, 3))
        test_add!(rand(Float32, 2, 3), 0.1, 5; acc=zeros(2, 3))  # linear index
        # zero cotangents
        test_add!(x, @thunk(ZeroTangent()), 2)
        test_add!(x, @thunk(ZeroTangent()), 1:2)
        test_add!(x, [ZeroTangent(), ZeroTangent()], 1:2)
        # structured arrays
        test_add!(Diagonal(rand(3)), [1.0, 2.0, 3.0], 2, :; acc=zeros(3, 3))
        test_add!(Symmetric(rand(3, 3)), 1.0, 2, 3; acc=zeros(3, 3))
        # arrays of arrays
        xs, acc = [Float32[1, 2], Float32[3, 4]], [zeros(2), zeros(2)]
        test_add!(xs, [0.1, 0.2], 2; acc)
        test_add!(xs, [[0.1, 0.2], [0.3, 0.4]], 1:2; acc)
        # GPU arrays: broadcasting, and copying to the CPU for repeated indices
        x_gpu = jl(Float32[1 2 3; 4 5 6])
        test_add!(x_gpu, jl([0.1, 0.2]), :, 2; acc=jl(zeros(2, 3)))
        test_add!(x_gpu, jl([0.5, 0.25, 1.0]), 1, jl([2, 2, 1]); acc=jl(zeros(2, 3)))
        # scalar index of a GPU array, without scalar indexing
        (_, ind), back = rrule(findmax, x_gpu)
        dx = back(Tangent{Any}(0.1 + 2.0im, NoTangent()))[2]
        @test dx.add!(jl(zeros(2, 3))) == jl([0 0 0; 0 0 Float64(0.1f0)])
    end

    @testset "cotangent must match the slice" begin
        for dy in ([0.5], 0.5, [0.1, 0.2])
            dx = rrule(getindex, rand(3), 1:3)[2](dy)[2]
            @test_throws DimensionMismatch unthunk(dx)
            @test_throws DimensionMismatch dx.add!(zeros(3))
        end
    end
end

# first & tail handled by getfield rules

@testset "view" begin
    test_frule(view, rand(3, 4), :, 1)
    test_frule(view, rand(3, 4), 2, [1, 1, 2])
    test_frule(view, rand(3, 4), 3, 4)

    test_rrule(view, rand(3, 4), :, 1)
    test_rrule(view, rand(3, 4), 2, [1, 1, 2])
    test_rrule(view, rand(3, 4), 3, 4)
end

@testset "setindex!" begin
    test_frule(setindex!, rand(3, 4), rand(), 1, 2)
    test_frule(setindex!, rand(3, 4), [1,10,100.0], :, 3)
end

@testset "unsafe_getindex" begin
    # In real life this is called only on some AbstractRanges, but easier to test on Array:
    test_frule(Base.unsafe_getindex, collect(1:0.1:2), 3)
    test_rrule(Base.unsafe_getindex, collect(1:0.1:2), 3)
end

@testset "eachslice" begin
    # Testing eachrow not collect∘eachrow leads to errors, e.g.
    # test_rrule: eachrow on Vector{Float64}: Error During Test at /Users/me/.julia/packages/ChainRulesTestUtils/8dFTY/src/testers.jl:195
    #   Got exception outside of a @test
    #   DimensionMismatch("second dimension of A, 6, does not match length of x, 5")
    # Probably similar to https://github.com/JuliaDiff/ChainRulesTestUtils.jl/issues/234 (about Broadcasted not Generator)

    test_rrule(collect ∘ eachrow, rand(5))
    test_rrule(collect ∘ eachrow, rand(3, 4))

    test_rrule(collect ∘ eachcol, rand(3, 4))
    @test_skip test_rrule(collect ∘ eachcol, Diagonal(rand(5)))  # works locally!

    test_rrule(collect ∘ eachslice, rand(3, 4, 5); fkwargs=(; dims=3))
    test_rrule(collect ∘ eachslice, rand(3, 4, 5); fkwargs=(; dims=(2,)))

    test_rrule(
        collect ∘ eachslice,
        FooTwoField.(rand(3, 4, 5), rand(3, 4, 5));
        check_inferred=false,
        fkwargs=(; dims=3),
    )

    # Make sure pulling back an array that mixes some AbstractZeros in works right
    _, back = rrule(eachcol, rand(3, 4))
    @test back([1:3, ZeroTangent(), 7:9, NoTangent()]) == (NoTangent(), [1 0 7 0; 2 0 8 0; 3 0 9 0])
    @test back([1:3, ZeroTangent(), 7:9, NoTangent()])[2] isa Matrix{Float64}
    @test back([ZeroTangent(), ZeroTangent(), NoTangent(), NoTangent()]) == (NoTangent(), [0 0 0 0; 0 0 0 0; 0 0 0 0])

    _, back = ChainRules.rrule(
        eachslice, FooTwoField.(rand(2, 3, 2), rand(2, 3, 2)); dims=3
    )
    @test back([fill(Tangent{Any}(; x=0.0, y=1.0), 2, 3), fill(ZeroTangent(), 2, 3)]) == (
        NoTangent(),
        cat(fill(Tangent{Any}(; x=0.0, y=1.0), 2, 3), fill(ZeroTangent(), 2, 3); dims=3),
    )

    # Second derivative rule
    test_rrule(ChainRules.∇eachslice, [rand(4) for _ in 1:3], rand(3, 4), Val(1))
    test_rrule(ChainRules.∇eachslice, [rand(3) for _ in 1:4], rand(3, 4), Val(2))
    test_rrule(ChainRules.∇eachslice, [rand(2, 3) for _ in 1:4], rand(2, 3, 4), Val(3))

    # eachslice: Make sure pulling back an array of thunks unthunks them and does not return all zeros.
    x = ones(Float32, 3)
    Δ = ones(Float32, 1)
    _, norm_back = ChainRules.rrule(norm, x)
    dx = norm_back(Δ)[2]
    @test dx isa AbstractThunk

    x = ones(Float32, 3, 1)
    _, eachcol_back = ChainRules.rrule(eachcol, x)
    Δ2 = [dx]
    dx2 = eachcol_back(Δ2)[2]
    @test all(dx2 .≉ 0f0)
end
