# A team of tasks for one transform. Starting a task costs about 6 µs on an EPYC 7702, one after the other,
# and a stage with 64 tasks therefore 0.4 ms before it computes anything. Inside `with_team` the helpers are started
# once and spin between the stages: `tasks(f, n)` posts the n parts of a stage, and the helpers and the caller claim
# them from a counter. The caller claims parts itself until none is left and waits only for parts that are running, so
# a helper that starts late, or never because its thread is busy, cannot block the transform.
#
# `ticket` holds the number of the stage in the upper 32 bits and the unclaimed parts in the lower ones, so that a
# claim by compare-and-swap cannot succeed on a later stage than the one read. `fun` and `data` belong to the posted stage:
# they are written before the ticket and stay until all its parts are finished.
mutable struct Team
  const size::Int
  fun::Ptr{Cvoid}
  data::Ptr{Cvoid}
  @atomic ticket::Int64
  @atomic running::Int           # parts of the stage that are not finished
  @atomic shift::Int             # helpers leave when it is no longer the one they were started for
  @atomic err::Any               # first exception of a part
end

# One stage: a C function pointer to `run_part` makes the call from the helpers static (juliac --trim).
mutable struct Stage{F}
  const f::F
  const team::Team
end
function run_part(s::Stage, i::Int)
  try
    s.f(i)
  catch e
    @atomicreplace s.team.err nothing => e
  end
  nothing
end

# Pauses before a waiting task lets other Julia tasks run, a few milliseconds. Longer than the stages of all but large
# transforms: with 64 tasks, yielding every 0.1 ms makes 128³ up to 1.6 times slower.
const SPINS = 1 << 18
@inline function spin(k)
  ccall(:jl_cpu_pause, Cvoid, ())
  GC.safepoint()
  k < SPINS && return k + 1
  yield()
  0
end

function run_parts!(t::Team)
  k = @atomic :acquire t.ticket
  while k & 0xffffffff > 0
    k, ok = @atomicreplace :acquire_release :acquire t.ticket k => k - 1
    if ok
      ccall(t.fun, Cvoid, (Ptr{Cvoid}, Int), t.data, Int(k & 0xffffffff))
      @atomic :acquire_release t.running -= 1
      k = @atomic :acquire t.ticket
    end
  end
end

function helper(t::Team, shift)
  k = 0
  while (@atomic :acquire t.shift) == shift
    run_parts!(t)
    k = spin(k)
  end
end

function run_stage!(t::Team, f::F, n) where {F}
  s = Stage{F}(f, t)
  GC.@preserve s begin
    t.fun = @cfunction(run_part, Cvoid, (Ref{Stage{F}}, Int))
    t.data = pointer_from_objref(s)
    @atomic :monotonic t.running = n
    @atomic :release t.ticket = (((@atomic :monotonic t.ticket) >> 32 + 1) << 32) | n
    run_parts!(t)
    k = 0
    while (@atomic :acquire t.running) > 0
      k = spin(k)
    end
  end
  e = @atomic t.err
  if e !== nothing
    @atomic t.err = nothing
    throw(e)
  end
  nothing
end

function start_helpers!(t::Team)
  shift = @atomic :monotonic t.shift
  for _ in 2:t.size
    Threads.@spawn helper(t, shift)
  end
end
dismiss!(t::Team) = (@atomic :acquire_release t.shift += 1; nothing)

# The team of the running task. The parts of a stage run without one, also on the caller, so tasks started inside a part
# are ordinary ones.
current_team() = get(task_local_storage(), :nfft_team, nothing)::Union{Nothing,Team}
set_team!(t) = (task_local_storage(:nfft_team, t); nothing)

# Run f() with a team of n tasks; without one for n = 1 and inside another team.
function with_team(f::F, n) where {F}
  (n == 1 || !ABLATION[].team || current_team() !== nothing) && return f()
  t = Team(n, C_NULL, C_NULL, 0, 0, 0, nothing)
  start_helpers!(t)
  set_team!(t)
  try
    f()
  finally
    set_team!(nothing)
    dismiss!(t)
  end
end

# Run f() without the helpers, for a stage with threads of its own (the 1D FFT of the backend): spinning, they would
# hold the threads it needs.
function without_team(f::F) where {F}
  t = current_team()
  t === nothing && return f()
  dismiss!(t); set_team!(nothing)
  r = f()
  set_team!(t); start_helpers!(t)
  r
end

# Run f(1), …, f(n) in parallel, by the team of the transform or as tasks of their own; inline for n = 1, so that
# single-threaded cores called from a parallel loop over slices spawn nothing.
function tasks(f::F, n) where {F}
  n == 1 && return (f(1); nothing)
  t = current_team()
  if t !== nothing
    set_team!(nothing)
    try
      run_stage!(t, f, n)
    finally
      set_team!(t)
    end
  else
    ts = Vector{Task}(undef, n)
    for it in 1:n
      ts[it] = Threads.@spawn f(it)
    end
    foreach(wait, ts)
  end
  nothing
end

# The numbers 1:n handed out to nt tasks. Each task starts in a range of its own and takes over from the ranges of the
# others when that is done. Neighbouring tiles then go to the same core, which finds their shared grid points and output
# in its cache, and the tasks do not all claim from one counter: with 64 threads a direct 2D transform takes 0.8 of the
# time of a single queue. The counters lie 128 bytes apart (two cache lines, which x86 fetches together).
struct WorkRanges
  next::Vector{Int}
  n::Int
  nt::Int
end
function WorkRanges(n, nt)
  next = Vector{Int}(undef, 16nt)
  for i in 1:nt; next[16i-15] = 1 + (i - 1) * n ÷ nt; end
  WorkRanges(next, n, nt)
end

# The next number for task `it`, 0 when none is left. `s` counts the ranges the task has found finished; returned for the next call.
@inline function claim(w::WorkRanges, it, s)
  while s < w.nt
    v = mod1(it + s, w.nt); stop = v * w.n ÷ w.nt
    GC.@preserve w begin
      p = pointer(w.next, 16v - 15)
      if unsafe_load(p, :monotonic) <= stop
        i = first(unsafe_modify!(p, +, 1, :monotonic))
        i <= stop && return i, s
      end
    end
    s += 1
  end
  0, s
end
