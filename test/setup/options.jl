# The run's test options (test/README.md "Choosing cases inside the tests"); test/runtests.jl
# defines TEST_OPTIONS in every test's module. Without an option each helper returns the loop's own values.
# Number options (--m, --n, --k, --ib, --block, --tile, --batch) replace a loop's values;
# --types, --uplo, --side, --trans, --diag keep the chosen values a loop has; --precisions replaces
# a loop's precision lists with the one given.

_test_option(name::Symbol) =
    isdefined(@__MODULE__, :TEST_OPTIONS) ? get(TEST_OPTIONS, name, nothing) : nothing

const _TEST_OPTIONS_USED = Dict{Symbol, Set{Any}}()   # chosen values that some loop ran
const _TEST_OPTIONS_SKIPPED = Dict{Symbol, Set{Any}}()   # chosen values of a case skipped with a note
const _TEST_NOTES = Set{String}()

# Prints `msg` once per test.
_test_note(msg::AbstractString) = msg in _TEST_NOTES || (push!(_TEST_NOTES, msg); println("Note: ", msg); nothing)

_test_used!(name::Symbol, values) = (union!(get!(Set{Any}, _TEST_OPTIONS_USED, name), values); nothing)
const _TEST_OPTIONS_SEEN = Set{Symbol}()   # options some loop of the test looked at
_test_seen!(name::Symbol) = (push!(_TEST_OPTIONS_SEEN, name); nothing)

"""
    test_params(; name = "meaning", ...)

Declares the number options a test takes, at the top of its file (read by `--params` and checked
by test/runtests.jl before the run). Does nothing when the test runs.
"""
test_params(; kw...) = nothing

"""
    test_types(types)

The element types of `types` chosen with `--types` (all of them without the option).
"""
function test_types(types)
    w = _test_option(:types)
    w === nothing && return Tuple(types)
    _test_seen!(:types)
    kept = Tuple(T for T in types if T in w)
    _test_used!(:types, kept)
    return kept
end

# --diag=U/N also selects loops written as `unit in (false, true)`.
_flag_value(v) = v isa Bool ? (v ? 'U' : 'N') : v

"""
    test_flags(name, values)
    test_flags(names, cases)

The values of the flag `name` (`:uplo`, `:side`, `:trans` or `:diag`) chosen with `--uplo=L`,
`--side=R`, `--trans=N,T` or `--diag=U` (all of `values` without the option). With a tuple of
names, the tuples of `cases` whose named entries are all chosen; `nothing` marks an entry that
is not a flag, e.g. `test_flags((:side, :uplo, nothing), ((side, uplo, f), ...))`.
"""
function test_flags(name::Symbol, values)
    w = _test_option(name)
    w === nothing && return Tuple(values)
    _test_seen!(name)
    kept = Tuple(v for v in values if _flag_value(v) in w)
    _test_used!(name, map(_flag_value, kept))
    return kept
end
function test_flags(names::Tuple, cases)
    kept = Tuple(c for c in cases if all(i -> (w = names[i] === nothing ? nothing : _test_option(names[i]);
                                                w === nothing || _flag_value(c[i]) in w), eachindex(names)))
    for (i, n) in enumerate(names)
        n === nothing || _test_option(n) === nothing || (_test_seen!(n); _test_used!(n, map(c -> _flag_value(c[i]), kept)))
    end
    return kept
end

"""
    test_precisions(lists; valid = P -> true)

The mixed-precision lists a loop runs: `lists`, or the one list given with `--precisions`, sorted
from least to most precise as the containers sort it. A list whose most precise type is not Float32
or Float64 (the containers' rule), or that `valid(P)` refuses (returning the reason as a string), is
skipped with a note.
"""
function test_precisions(lists; valid = _ -> true)
    w = _test_option(:precisions)
    w === nothing && return Tuple(lists)
    _test_seen!(:precisions)
    P = sort(DataType[w...]; by = sizeof)
    if sizeof(P[end]) < 4
        _test_note("skipped precisions=$(join(P, ",")): the most precise type must be Float32 or Float64")
        return ()
    end
    _test_valid((:precisions,), (P,), valid) || return ()
    _test_used!(:precisions, (Tuple(w),))
    return (P,)
end

# Prints a skipped case once, with the reason `valid` gave.
_test_show(v) = v isa AbstractVector ? join(v, ",") : string(v)
function _test_valid(names, c, valid)
    r = valid(c...)
    r === true && return true
    for (n, v) in zip(names, c)
        n === nothing || push!(get!(Set{Any}, _TEST_OPTIONS_SKIPPED, n), n === :precisions ? Tuple(v) : v)
    end
    _test_note("skipped " * join((string(n, "=", _test_show(v)) for (n, v) in zip(names, c) if n !== nothing), ", ") *
               ": " * string(r))
    return false
end

"""
    test_values(name, values; valid = v -> true)

The values of a loop over the number `name` (`:m`, `:n`, `:k`, `:ib`, `:block`, `:tile`, `:batch`):
`values`, or those given with `--name=...`. Given values the test cannot take are skipped with a
note: `valid(v)` returns `true` or the reason as a string.
"""
function test_values(name::Symbol, values; valid = _ -> true)
    w = _test_option(name)
    w === nothing && return Tuple(values)
    kept = Tuple(v for v in w if _test_valid((name,), (v,), valid))
    _test_used!(name, kept)
    return kept
end

"""
    test_cases(names, cases; valid = (c...) -> true)

The tuples a loop runs, e.g. `(m, n, ib) in test_cases((:m, :n, :ib), ((20, 7, 3), ...))`: `cases`,
or, when some of `names` are given as options, every combination of the given values with the
values of `cases` in the other entries (taken together, as `cases` pairs them). `nothing` marks an
entry that is not an option. Combinations the test cannot take are skipped with a note:
`valid(c...)` returns `true` or the reason as a string.
"""
function test_cases(names::Tuple, cases; valid = (_...) -> true)
    given = map(n -> n !== nothing && _test_option(n) !== nothing, names)
    any(given) || return Tuple(cases)
    idx_given = Tuple(i for i in eachindex(names) if given[i])
    idx_rest = Tuple(i for i in eachindex(names) if !given[i])
    rest = unique(Tuple(c[i] for i in idx_rest) for c in cases)
    out = Any[]
    for g in Iterators.product((_test_option(names[i]) for i in idx_given)...), r in rest
        c = Vector{Any}(undef, length(names))
        for (j, i) in enumerate(idx_given); c[i] = g[j]; end
        for (j, i) in enumerate(idx_rest); c[i] = r[j]; end
        t = Tuple(c)
        _test_valid(names, t, valid) && push!(out, t)
    end
    for i in idx_given
        _test_used!(names[i], (c[i] for c in out))
    end
    return Tuple(out)
end

const _NUMBER_OPTION_NAMES = (:m, :n, :k, :ib, :block, :tile, :batch)

"""
    report_test_options()

After a test: prints the chosen values that no loop of the test ran, for the options the test has
loops for (test/runtests.jl calls it).
"""
function report_test_options()
    isdefined(@__MODULE__, :TEST_OPTIONS) || return nothing
    for (name, w) in pairs(TEST_OPTIONS)
        (w === nothing || name === :threads || !(name in _TEST_OPTIONS_SEEN || name in _NUMBER_OPTION_NAMES)) && continue
        used = get(_TEST_OPTIONS_USED, name, Set{Any}())
        skipped = get(_TEST_OPTIONS_SKIPPED, name, Set{Any}())
        if name === :precisions
            isempty(used) && isempty(skipped) && _test_note("--precisions was not used by this test")
            continue
        end
        unused = [v for v in w if !(v in used) && !(v in skipped)]
        isempty(unused) || _test_note("--$name=$(join(unused, ",")) was not used by this test (it has no such case)")
    end
    return nothing
end

"""
    test_threads()

The number of threads of the checks that run parallel routines in a child Julia (`--threads`, default 4).
"""
test_threads() = something(_test_option(:threads), 4)
