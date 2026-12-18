# Threading, BLAS-pinning, and HDF5-serialization helpers shared across GPEC modules.

import HDF5
import LinearAlgebra: BLAS

const _GLOBAL_THREADING = Threads.Atomic{Bool}(true)
const _SCOPED_THREADING = Base.ScopedValues.ScopedValue{Union{Nothing,Bool}}(nothing)

const _BLAS_PIN_LOCK = ReentrantLock()
const _BLAS_PIN_COUNT = Ref{Int}(0)
const _BLAS_SAVED_NTHREADS = Ref{Int}(0)
const _GLOBAL_BLAS_PINNED = Ref{Bool}(false)

const _HDF5_LOCK = ReentrantLock()

"""
    threading_enabled() -> Bool

Return whether GPEC internal multithreading is enabled for the current task. Checks the
task-local scope set by [`with_threading`](@ref) first, falling back to the global default
controlled by [`set_threading!`](@ref) (initially `true`).
"""
@inline function threading_enabled()::Bool
    scoped = _SCOPED_THREADING[]
    return scoped === nothing ? _GLOBAL_THREADING[] : scoped
end

"""
    effective_nthreads() -> Int

Number of threads GPEC internal parallel regions should target (`Threads.nthreads()` when
[`threading_enabled`](@ref) is `true`, otherwise `1`).
"""
@inline effective_nthreads()::Int = threading_enabled() ? Threads.nthreads() : 1

function _acquire_serial_blas_pin_locked!()
    if _BLAS_PIN_COUNT[] == 0
        n = BLAS.get_num_threads()
        _BLAS_SAVED_NTHREADS[] = n
        n != 1 && BLAS.set_num_threads(1)
    end
    _BLAS_PIN_COUNT[] += 1
    return nothing
end

function _release_serial_blas_pin_locked!()
    _BLAS_PIN_COUNT[] -= 1
    if _BLAS_PIN_COUNT[] == 0
        saved = _BLAS_SAVED_NTHREADS[]
        saved > 0 && BLAS.get_num_threads() != saved && BLAS.set_num_threads(saved)
    end
    return nothing
end

_acquire_serial_blas_pin!() = @lock _BLAS_PIN_LOCK _acquire_serial_blas_pin_locked!()
_release_serial_blas_pin!() = @lock _BLAS_PIN_LOCK _release_serial_blas_pin_locked!()

"""
    set_threading!(enabled::Bool; serial_blas::Bool=!enabled)

Set the process-wide default for GPEC internal multithreading (initially `true`). Call
`set_threading!(false)` at the start of an MPI worker or outer-threaded scan script to
disable internal threading globally without changing Julia's thread count; see
[`with_threading`](@ref) for a task-scoped toggle.

When `serial_blas` is `true` (default when `enabled == false`), `set_threading!` also holds a
process-wide, reference-counted serial-BLAS pin (`BLAS.set_num_threads(1)`), releasing it and
restoring the pre-pin BLAS thread count when called with `serial_blas=false` (e.g.
`set_threading!(true)`).
"""
function set_threading!(enabled::Bool; serial_blas::Bool=!enabled)
    @lock _BLAS_PIN_LOCK begin
        _GLOBAL_THREADING[] = enabled
        if serial_blas && !_GLOBAL_BLAS_PINNED[]
            _acquire_serial_blas_pin_locked!()
            _GLOBAL_BLAS_PINNED[] = true
        elseif !serial_blas && _GLOBAL_BLAS_PINNED[]
            _GLOBAL_BLAS_PINNED[] = false
            _release_serial_blas_pin_locked!()
        end
    end
    return nothing
end

"""
    with_threading(f, enabled::Bool; serial_blas::Bool=!enabled)

Run `f()` with GPEC internal multithreading set to `enabled` for the current task and any
tasks it spawns, automatically restoring the previous setting on return or error. When
`serial_blas` is `true` (default when `enabled == false`), BLAS threads are also pinned to 1
via [`with_serial_blas`](@ref) so concurrent outer-threaded GPEC solves do not oversubscribe
or race on BLAS reductions. Because `BLAS.set_num_threads` is process-global, this pin
applies to the entire process while active (affecting concurrent solves too).
"""
function with_threading(f, enabled::Bool; serial_blas::Bool=!enabled)
    run() = Base.ScopedValues.with(f, _SCOPED_THREADING => enabled)
    return serial_blas ? with_serial_blas(run) : run()
end

"""
    with_serial_blas(f)

Execute `f()` with BLAS pinned process-wide to 1 thread using a reference-counted lock.
Concurrent callers increment the active pin count without resetting BLAS prematurely or
clobbering the original thread count; only the last active caller restores the pre-pin
`BLAS.get_num_threads()`.
"""
function with_serial_blas(f)
    _acquire_serial_blas_pin!()
    try
        return f()
    finally
        _release_serial_blas_pin!()
    end
end

"""
    hdf5_open(f::Function, args...; kwargs...)

Wrapper around `HDF5.h5open(f, args...; kwargs...)` backed by a package-wide `ReentrantLock`
so whole-file opens and multi-dataset writes/reads are serialized across Julia threads.
"""
hdf5_open(f::Function, args...; kwargs...) = @lock _HDF5_LOCK HDF5.h5open(f, args...; kwargs...)

"""
    @gpec_threads [schedule] for ... end

Run a `for` loop with `Threads.@threads` (`:dynamic` or `:greedy`) when
`threading_enabled() && Threads.nthreads() > 1`, automatically holding a process-wide,
reference-counted serial-BLAS pin (`BLAS.set_num_threads(1)`) while threaded and leaving BLAS
threads untouched when running serially. Rejects `:static` scheduling so GPEC routines remain
nestable inside outer `Threads.@threads` or `@spawn` calls.
"""
macro gpec_threads(args...)
    if length(args) == 1
        sched = :dynamic
        loop = args[1]
    elseif length(args) == 2
        raw_sched, loop = args
        sched = raw_sched isa QuoteNode ? raw_sched.value : raw_sched
    else
        throw(ArgumentError("@gpec_threads expects `@gpec_threads [sched] for ... end`"))
    end
    sched in (:dynamic, :greedy) ||
        throw(ArgumentError("@gpec_threads only supports :dynamic or :greedy scheduling (got :$sched)"))
    (loop isa Expr && loop.head === :for) ||
        throw(ArgumentError("@gpec_threads requires a `for` loop expression"))
    threads_call = if sched === :dynamic
        Expr(:macrocall, GlobalRef(Base.Threads, Symbol("@threads")), __source__, loop)
    else
        Expr(:macrocall, GlobalRef(Base.Threads, Symbol("@threads")), __source__, QuoteNode(sched), loop)
    end
    threaded_block = quote
        $(GlobalRef(@__MODULE__, :_acquire_serial_blas_pin!))()
        try
            $(esc(threads_call))
        finally
            $(GlobalRef(@__MODULE__, :_release_serial_blas_pin!))()
        end
    end
    return Expr(
        :if,
        :($(GlobalRef(@__MODULE__, :threading_enabled))() && $(GlobalRef(Base.Threads, :nthreads))() > 1),
        threaded_block,
        esc(loop)
    )
end

function _parallel_workspace_chunk(f::F, init::I, sub::AbstractUnitRange{Int}) where {F,I}
    ws = init()
    for i in sub
        f(i, ws)
    end
    return nothing
end

function _parallel_workspace_greedy(f::F, init::I, next::Threads.Atomic{Int}, last_idx::Int) where {F,I}
    ws = init()
    while true
        i = Threads.atomic_add!(next, 1)
        i > last_idx && break
        f(i, ws)
    end
    return nothing
end

"""
    parallel_for_workspace(f, init, range::AbstractUnitRange{Int}; greedy::Bool=false)

Execute `f(i, ws)` over `i in range`, creating one private workspace `ws = init()` per worker
task rather than indexing by `Threads.threadid()`. Runs serially with a single workspace (and
without modifying BLAS threads) when `effective_nthreads() <= 1` or `length(range) <= 1`.
When running in parallel, holds a process-wide, reference-counted serial-BLAS pin; `greedy=false`
(default) splits `range` into contiguous per-task chunks to preserve spline search-hint
locality, while `greedy=true` uses atomic work-stealing across `min(effective_nthreads(), length(range))` tasks.
"""
function parallel_for_workspace(f::F, init::I, range::AbstractUnitRange{Int}; greedy::Bool=false) where {F,I}
    n = length(range)
    n == 0 && return nothing
    nt = min(effective_nthreads(), n)
    nt <= 1 && return _parallel_workspace_chunk(f, init, range)
    first_idx = first(range)
    last_idx = last(range)
    with_serial_blas() do
        if greedy
            next = Threads.Atomic{Int}(first_idx)
            @sync for _ in 1:nt
                Threads.@spawn _parallel_workspace_greedy(f, init, next, last_idx)
            end
        else
            base, rem = divrem(n, nt)
            @sync begin
                offset = 0
                for t in 1:nt
                    len = base + (t <= rem ? 1 : 0)
                    sub = (first_idx+offset):(first_idx+offset+len-1)
                    offset += len
                    Threads.@spawn _parallel_workspace_chunk(f, init, sub)
                end
            end
        end
    end
    return nothing
end
