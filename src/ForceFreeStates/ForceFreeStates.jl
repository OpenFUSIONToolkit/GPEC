module ForceFreeStates

using LinearAlgebra
using LinearAlgebra.LAPACK
using TOML
using FFTW
using OrdinaryDiffEq
using HDF5
using JLD2
using FastInterpolations
using AdaptiveArrayPools
using Roots
using FastGaussQuadrature: gausslobatto
using QuadGK: quadgk, quadgk!
import CommonSolve

import ..Equilibrium
import ..Utilities
import ..Utilities: save_to_hdf5
using ..Utilities.HermiteFEM: hermite_basis, pack_grid
import ..Vacuum
import ..InnerLayer
using Printf
using DoubleFloats
import StaticArrays: @MMatrix

# Types with cross-subsystem consumers, loaded before the code that dispatches on them
include("Surfaces/Types.jl")
include("Integrators.jl")
include("CoreTypes.jl")
include("Riccati/Types.jl")
include("Fourfit.jl")
include("Matching/DeltaPrime.jl")

include("EulerLagrange.jl")

# Singular-surface machinery: finding/filtering, Frobenius asymptotics, GGJ coefficients
include("Surfaces/Finding.jl")
include("Surfaces/Asymptotics.jl")
include("Surfaces/Crossing.jl")
include("Surfaces/ResistEval.jl")

# Outer<->inner resistive matching
include("Matching/ResonantMatch.jl")

include("FixedKineticMatrices.jl")
include("Kinetic.jl")
include("FixedBoundaryStability.jl")
include("Utils.jl")
include("Free.jl")

# Chunked fundamental-matrix (Riccati/STRIDE) driver
include("Riccati/Propagators.jl")
include("Riccati/Crossings.jl")
include("Riccati/DeltaPrimeBVP.jl")
include("Riccati/OuterBasis.jl")
include("Riccati/Driver.jl")

# RDCON outer-region singular Galerkin Δ′ solver (gal_solve port)
include("Galerkin/GalerkinStructs.jl")
include("Galerkin/GalerkinGrid.jl")
include("Galerkin/GalerkinAssembly.jl")
include("Galerkin/GalerkinSolution.jl")
include("Galerkin/GalerkinSolve.jl")


# The published solve product; last, so it can name every type the stages above define.
include("Result.jl")

# Post-solve inner-layer matching: consumes and produces ForceFreeStatesResult, so it loads
# after the result machinery.
include("Matching/MatchProblem.jl")
include("InputSnapshot.jl")
include("Output.jl")
include("Run.jl")
include("ForceBalance.jl")
include("Inertia.jl")
include("InertiaOutput.jl")

# Small tolerance and root-finder iteration cap used throughout ForceFreeStates
global eps = 1e-10
global itmax = 50

end
